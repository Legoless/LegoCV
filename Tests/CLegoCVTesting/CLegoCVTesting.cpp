#include "CLegoCVTesting.h"
#include "Internal.hpp"

#include <atomic>
#include <cstring>
#include <stdexcept>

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

class TrackingAllocator final : public cv::MatAllocator {
 public:
  cv::UMatData *allocate(int dims, const int *sizes, int type, void *data, size_t *step, cv::AccessFlag flags,
                         cv::UMatUsageFlags usage) const override {
    cv::UMatData *u = cv::Mat::getStdAllocator()->allocate(dims, sizes, type, data, step, flags, usage);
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
uint16_t lcvt_bfloat_bits(float value) noexcept {
  const cv::bfloat b(value);
  uint16_t bits;
  static_assert(sizeof b == sizeof bits, "");
  std::memcpy(&bits, &b, sizeof bits);
  return bits;
}
