#include "CLegoCVTesting.h"
#include "Internal.hpp"

#include <atomic>
#include <cstring>
#include <memory>
#include <stdexcept>

#include <opencv2/flann.hpp>
#include <opencv2/video/tracking.hpp>

#if LCV_CHECK_INPUTS
#include "Generated/lcv_runtime.hpp"
#include "Generated/InputChecks.hpp"

bool lcvt_detects_guard_write(int row) noexcept {
  return lcv::guard([&] {
    cv::Mat owner(6, 8, CV_8U, cv::Scalar(17));
    lcv_mat view;
    view.m = owner(cv::Rect(1, 1, 4, 4));
    const lcv_mat *input = &view;
    lcv::InputChecks audit("guard_control");
    audit.input("src", input);
    auto &neighbour = input->m.data[row * input->m.step[0] + input->m.cols];
    neighbour ^= 1;
    bool detected = false;
    audit.changes([&](const char *name) { detected = std::strcmp(name, "src") == 0; });
    neighbour ^= 1;
    CV_Assert(detected);
  }) == 0;
}

bool lcvt_detects_unwritten_reuse() noexcept {
  return lcv::guard([] {
    lcv_mat destination;
    destination.m = cv::Mat(2, 2, CV_16SC2, cv::Scalar::all(0));
    const auto *old = destination.m.data;
    CV_Assert(lcv_mat_begin_output(&destination) == 0);
    destination.m.create(2, 2, CV_16SC2);
    lcv_mat_end_output(&destination);
    CV_Assert(destination.m.data == old);
    // Leave the last byte untouched, as an incomplete into: operation would.
    const size_t last = destination.m.total() * destination.m.elemSize() - 1;
    std::memset(destination.m.data, 42, last);
    const char *fill = std::getenv("LCV_OUTPUT_FILL");
    CV_Assert(fill && destination.m.data[last] == std::atoi(fill));
  }) == 0;
}
#endif

namespace {

/// Shared by the thread that tracks and every buffer it allocated. The last one deletes it.
struct Tracker {
  std::atomic<int64_t> allocated{0};
  std::atomic<int64_t> users{1};
  void release() {
    if (--users == 0) delete this;
  }
};
thread_local Tracker *current = nullptr;
thread_local bool failAllocations = false;

class TrackingAllocator final : public cv::MatAllocator {
 public:
  cv::UMatData *allocate(int dims, const int *sizes, int type, void *data, size_t *step, cv::AccessFlag flags,
                         cv::UMatUsageFlags usage) const override {
    if (failAllocations) throw std::bad_alloc();
    cv::UMatData *u = cv::Mat::getStdAllocator()->allocate(dims, sizes, type, data, step, flags, usage);
#if LCV_CHECK_INPUTS
    // Cover OpenCV's own allocations too, including matrices it assigns to a result.
    if (!data) lcv::fillOutput(u);
#endif
    u->prevAllocator = u->currAllocator = this;
    if (current) {
      ++current->allocated;
      ++current->users;
      u->userdata = current;
    }
    return u;
  }
  bool allocate(cv::UMatData *u, cv::AccessFlag flags, cv::UMatUsageFlags usage) const override {
    return cv::Mat::getStdAllocator()->allocate(u, flags, usage);
  }
  void deallocate(cv::UMatData *u) const override {
    auto *tracker = static_cast<Tracker *>(u->userdata);
    cv::Mat::getStdAllocator()->deallocate(u);
    if (tracker) tracker->release();
  }
};

// Installed before main(), because changing it later would race with running tests.
const bool installed = [] {
  cv::Mat::setDefaultAllocator(new TrackingAllocator());
#if LCV_CHECK_INPUTS
  // Point-cloud extraction appends groups of rows as its worker threads finish.
  cv::setNumThreads(1);
#endif
  return true;
}();

}  // namespace

void lcvt_start_tracking(void) noexcept {
  if (!installed || current) std::abort();
  current = new Tracker();
}
int64_t lcvt_allocated_buffers(void) noexcept { return current->allocated; }
int64_t lcvt_live_buffers(void) noexcept { return current->users - 1; }
void lcvt_stop_tracking(void) noexcept {
  current->release();
  current = nullptr;
}
void lcvt_fail_allocations(bool fail) noexcept { failAllocations = fail; }

lcv_status lcvt_throw(lcvt_exception exception) noexcept {
  return lcv::guard([&] {
    switch (exception) {
      case LCVT_BAD_ALLOC: throw std::bad_alloc();
      case LCVT_RUNTIME_ERROR: throw std::runtime_error("something else failed");
      case LCVT_INT: throw 42;
      case LCVT_CV_ERROR: throw cv::Exception(cv::Error::StsParseError, "bad file", "parse", "", 0);
      case LCVT_CV_CODE_ZERO: throw cv::Exception(cv::Error::StsOk, "no code", "f", "", 0);
    }
  });
}

const char *lcvt_type_name(const lcv_mat *m) noexcept {
  thread_local std::string name;
  name = cv::typeToString(m->m.type());
  return name.c_str();
}
double lcvt_sum(const lcv_mat *m) noexcept { return cv::sum(m->m)[0]; }
lcv_status lcvt_alias(const lcv_mat *m, lcv_mat **out) noexcept {
  return lcv::guard([&] { *out = lcv::newHandle(m->m); });
}

// The caller keeps m alive. This header has no UMatData to keep the pixels alive on its own.
static cv::Mat unowned(const cv::Mat &m) {
  return cv::Mat(m.dims, m.size.p, m.type(), m.data, m.step.p);
}

lcv_status lcvt_unowned(const lcv_mat *m, lcv_mat **out) noexcept {
  return lcv::guard([&] { *out = lcv::newHandle(unowned(m->m)); });
}
lcv_status lcvt_mixed_vector(const lcv_mat *m, lcv_mat ***out, size_t *count) noexcept {
  return lcv::guard([&] { lcv::copyOut({m->m, unowned(m->m), m->m}, out, count); });
}

namespace {
/// Writes to the pixels in place. `m += 1` would take a matrix of four or fewer values for a scalar.
void addOne(cv::Mat &m) {
  if (m.empty()) return;
  CV_Assert(m.depth() == CV_8U);
  m.forEach<uchar>([](uchar &value, const int *) { ++value; });
}
}  // namespace

struct lcvt_keeper {
  cv::Mat state;
  std::vector<cv::Mat> all;
};

lcvt_keeper *lcvt_keeper_new(void) noexcept { return new (std::nothrow) lcvt_keeper(); }
void lcvt_keeper_free(lcvt_keeper *k) noexcept { delete k; }
lcv_status lcvt_keeper_set_state(lcvt_keeper *k, const lcv_mat *m) noexcept {
  return lcv::guard([&] { k->state = m->m; });
}
lcv_status lcvt_keeper_create_state(lcvt_keeper *k, int32_t rows, int32_t cols) noexcept {
  return lcv::guard([&] { k->state.create(rows, cols, CV_8U); });
}
lcv_status lcvt_keeper_state(const lcvt_keeper *k, lcv_mat **out) noexcept {
  return lcv::guard([&] { *out = lcv::newHandle(k->state); });
}
lcv_status lcvt_keeper_step(lcvt_keeper *k, lcv_mat **out) noexcept {
  return lcv::guard([&] {
    addOne(k->state);
    for (cv::Mat &m : k->all) addOne(m);
    *out = lcv::newHandle(k->state);
  });
}
lcv_status lcvt_keeper_fill(const lcvt_keeper *k, lcv_mat *dst) noexcept {
  return lcv::guard([&] { dst->m = k->state; });
}
lcv_status lcvt_keeper_update(lcvt_keeper *k, lcv_mat *m) noexcept {
  return lcv::guard([&] {
    addOne(m->m);
    k->state = m->m;
  });
}
lcv_status lcvt_keeper_sum(const lcvt_keeper *, const lcv_mat *m, double *out) noexcept {
  return lcv::guard([&] {
    const cv::Mat copy = m->m;  // a header that lives only during the call
    *out = cv::sum(copy)[0];
  });
}
lcv_status lcvt_keeper_change(const lcvt_keeper *, const lcv_mat *const *items, size_t count) noexcept {
  return lcv::guard([&] {
    for (size_t i = 0; i < count; ++i) addOne(const_cast<cv::Mat &>(items[i]->m));
  });
}
lcv_status lcvt_keeper_set_all(lcvt_keeper *k, const lcv_mat *const *items, size_t count) noexcept {
  return lcv::guard([&] { k->all = lcv::mats(items, count); });
}
lcv_status lcvt_keeper_all(const lcvt_keeper *k, lcv_mat ***out, size_t *count) noexcept {
  return lcv::guard([&] { lcv::copyOut(k->all, out, count); });
}

struct lcvt_kalman {
  cv::KalmanFilter filter{2, 1, 0, CV_32F};
};

lcv_status lcvt_kalman_new(lcvt_kalman **out) noexcept {
  return lcv::guard([&] {
    auto k = std::make_unique<lcvt_kalman>();
    // The position grows by the speed in every step.
    k->filter.transitionMatrix = cv::Mat(cv::Matx22f(1, 1, 0, 1), true);
    *out = k.release();
  });
}
void lcvt_kalman_free(lcvt_kalman *k) noexcept { delete k; }
lcv_status lcvt_kalman_predict(lcvt_kalman *k, lcv_mat **out) noexcept {
  return lcv::guard([&] { *out = lcv::newHandle(k->filter.predict()); });
}
lcv_status lcvt_kalman_set_state_post(lcvt_kalman *k, const lcv_mat *m) noexcept {
  return lcv::guard([&] { k->filter.statePost = m->m; });
}
lcv_status lcvt_kalman_state_post(const lcvt_kalman *k, lcv_mat **out) noexcept {
  return lcv::guard([&] { *out = lcv::newHandle(k->filter.statePost); });
}

uint16_t lcvt_bfloat_bits(float value) noexcept {
  const cv::bfloat b(value);
  uint16_t bits;
  static_assert(sizeof b == sizeof bits, "");
  std::memcpy(&bits, &b, sizeof bits);
  return bits;
}

lcv_status lcvt_save_search_index(const lcv_mat *features, const char *path) noexcept {
  return lcv::guard([&] {
    const auto distance = features->m.type() == CV_8U ? cvflann::FLANN_DIST_HAMMING : cvflann::FLANN_DIST_L2;
    cv::flann::Index(features->m, cv::flann::LinearIndexParams(), distance).save(path);
  });
}
