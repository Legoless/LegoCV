#include "Internal.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>

// MARK: Element types

namespace {

struct DepthInfo {
  lcv_depth depth;
  int cv;
  const char *name;
};

// Indexed by lcv_depth.
constexpr DepthInfo kDepths[] = {
    {LCV_DEPTH_UINT8, CV_8U, "uint8"},
    {LCV_DEPTH_INT8, CV_8S, "int8"},
    {LCV_DEPTH_UINT16, CV_16U, "uint16"},
    {LCV_DEPTH_INT16, CV_16S, "int16"},
    {LCV_DEPTH_UINT32, CV_32U, "uint32"},
    {LCV_DEPTH_INT32, CV_32S, "int32"},
    {LCV_DEPTH_UINT64, CV_64U, "uint64"},
    {LCV_DEPTH_INT64, CV_64S, "int64"},
    {LCV_DEPTH_FLOAT16, CV_16F, "float16"},
    {LCV_DEPTH_BFLOAT16, CV_16BF, "bfloat16"},
    {LCV_DEPTH_FLOAT32, CV_32F, "float32"},
    {LCV_DEPTH_FLOAT64, CV_64F, "float64"},
    {LCV_DEPTH_BOOL, CV_Bool, "bool"},
    {LCV_DEPTH_FLOAT8_E4M3FN, CV_8F_E4M3FN, "float8E4M3FN"},
    {LCV_DEPTH_FLOAT8_E4M3FNUZ, CV_8F_E4M3FNUZ, "float8E4M3FNUZ"},
};
constexpr int kDepthCount = sizeof(kDepths) / sizeof(kDepths[0]);

constexpr bool isInOrder() {
  for (int i = 0; i < kDepthCount; ++i)
    if (kDepths[i].depth != i) return false;
  return true;
}
static_assert(isInOrder(), "kDepths is indexed by lcv_depth");
static_assert(kDepthCount == CV_DEPTH_CURR_MAX, "OpenCV has a new element type: add it to lcv_depth and Mat.Depth");

}  // namespace

namespace lcv {

int cvDepth(lcv_depth depth) { return kDepths[depth].cv; }

int cvType(lcv_depth depth, int32_t channels) {
  if (channels < 1 || channels > CV_CN_MAX)
    fail(cv::Error::BadNumChannels, cv::format("%d channels, but 1 to %d are possible", channels, CV_CN_MAX), "Mat");
  return CV_MAKETYPE(cvDepth(depth), channels);
}

lcv_depth depthFromCV(int depth) noexcept {
  for (const auto &info : kDepths)
    if (info.cv == depth) return info.depth;
  return LCV_DEPTH_UINT8;  // Not reachable: kDepths covers every code.
}

}  // namespace lcv

size_t lcv_depth_size(lcv_depth depth) noexcept { return CV_ELEM_SIZE1(kDepths[depth].cv); }

// MARK: Helpers

namespace {

/// Owns memory that came from outside. `UMatData::handle` holds the context.
class WrappingAllocator final : public cv::MatAllocator {
 public:
  struct Owner {
    void *context;
    void (*release)(void *);
  };

  cv::UMatData *allocate(int dims, const int *sizes, int type, void *data, size_t *step, cv::AccessFlag flags,
                         cv::UMatUsageFlags usage) const override {
    return cv::Mat::getStdAllocator()->allocate(dims, sizes, type, data, step, flags, usage);
  }
  bool allocate(cv::UMatData *data, cv::AccessFlag, cv::UMatUsageFlags) const override { return data != nullptr; }
  void deallocate(cv::UMatData *data) const override {
    const std::unique_ptr<Owner> owner(static_cast<Owner *>(data->handle));
    delete data;
    owner->release(owner->context);
  }

  static const WrappingAllocator &shared() {
    // Never destroyed, because a Mat can outlive static objects.
    static const WrappingAllocator *instance = new WrappingAllocator();
    return *instance;
  }
};

/// A shape that is known to be valid: at most `MAX_DIMS` sizes that fit in `int`, and a byte
/// count that fits in `ptrdiff_t`. OpenCV checks none of this.
struct Shape {
  std::array<int, cv::MatShape::MAX_DIMS> sizes{};
  int dims = 0;
  size_t total = 1;

  Shape(const ptrdiff_t *shape, size_t count, int type, const char *function) {
    if (count > sizes.size())
      lcv::fail(cv::Error::StsOutOfRange,
                cv::format("%zu dimensions, but at most %zu are possible", count, sizes.size()), function);
    dims = static_cast<int>(count);
    bool overflow = false;
    size_t bytes = CV_ELEM_SIZE(type);
    for (int i = 0; i < dims; ++i) {
      if (shape[i] < 0 || shape[i] > std::numeric_limits<int>::max())
        lcv::fail(cv::Error::StsOutOfRange, cv::format("Size %td of dimension %d is out of range", shape[i], i),
                  function);
      sizes[i] = static_cast<int>(shape[i]);
      total *= static_cast<size_t>(sizes[i]);
      overflow |= __builtin_mul_overflow(bytes, static_cast<size_t>(sizes[i]), &bytes);
    }
    if (overflow || bytes > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()))
      lcv::fail(cv::Error::StsOutOfRange, "The matrix is too large", function);
  }
};

/// A header for part of the memory of `owner`, which stays alive as long as the header.
///
/// The header does not know about the pixels around it. OpenCV's filters use them on a region made
/// with `cv::Mat(m, rect)`, so two matrices with equal pixels could give different results.
cv::Mat share(const cv::Mat &owner, int dims, const int *sizes, int type, uchar *data, const size_t *steps) {
  cv::Mat header(dims, sizes, type, data, steps);
  header.u = owner.u;
  header.addref();
  return header;
}

/// Calls `body(pointer, bytes)` for every run along the last dimension.
template <class Body> void forEachRow(const cv::Mat &m, Body &&body) {
  if (m.empty()) return;
  const int last = m.dims - 1;
  const size_t bytes = (m.dims == 0 ? 1 : m.size[last]) * m.elemSize();
  std::array<int, cv::MatShape::MAX_DIMS> index{};
  const uchar *row = m.data;
  while (true) {
    body(row, bytes);
    int d = last - 1;
    for (; d >= 0; --d) {
      row += m.step[d];
      if (++index[d] < m.size[d]) break;
      row -= m.step[d] * static_cast<size_t>(m.size[d]);
      index[d] = 0;
    }
    if (d < 0) return;
  }
}

/// `cv::Mat::isContinuous` is also false for packed matrices with more than `INT_MAX` values.
bool isPacked(const cv::Mat &m) noexcept {
  size_t expected = m.elemSize();
  for (int i = m.dims - 1; i >= 0; --i) {
    if (m.size[i] > 1 && m.step[i] != expected) return false;
    expected *= static_cast<size_t>(m.size[i]);
  }
  return true;
}

void checkElementType(const cv::Mat &m, lcv_depth depth, size_t elementSize, const char *function) {
  if (m.depth() != lcv::cvDepth(depth) || m.elemSize1() != elementSize)
    lcv::fail(cv::Error::StsUnmatchedFormats,
              cv::format("The elements are %s, not %s", kDepths[lcv::depthFromCV(m.depth())].name, kDepths[depth].name),
              function);
}

/// The offset for indices into the first dimensions. `expected` is how many there must be.
size_t offset(const cv::Mat &m, const ptrdiff_t *indices, size_t count, int expected, const char *function) {
  if (count != static_cast<size_t>(expected))
    lcv::fail(cv::Error::StsBadArg, cv::format("%zu indices, but %d are needed", count, expected), function);
  size_t result = 0;
  for (int i = 0; i < expected; ++i) {
    if (indices[i] < 0 || indices[i] >= m.size[i])
      lcv::fail(cv::Error::StsOutOfRange,
                cv::format("Index %td is out of range for dimension %d of size %d", indices[i], i, m.size[i]),
                function);
    result += static_cast<size_t>(indices[i]) * m.step[i];
  }
  return result;
}

}  // namespace

namespace lcv {

lcv_mat *newHandle(cv::Mat m) {
  auto handle = std::make_unique<lcv_mat>();
  handle->m = m.data && !m.u ? m.clone() : std::move(m);
  lcv_mat_discard_unallocated(handle.get());
  return handle.release();
}

}  // namespace lcv

// MARK: Creating and releasing

lcv_mat *lcv_mat_new_empty(void) noexcept { return new (std::nothrow) lcv_mat(); }

lcv_status lcv_mat_new(const ptrdiff_t *shape, size_t dims, lcv_depth depth, int32_t channels, const void *elements,
                       size_t count, size_t element_size, lcv_mat **out) noexcept {
  return lcv::guard([&] {
    const char *function = "Mat.init";
    const int type = lcv::cvType(depth, channels);
    const Shape s(shape, dims, type, function);
    if (element_size != 0) {
      if (element_size != lcv_depth_size(depth))
        lcv::fail(cv::Error::StsUnmatchedFormats, "The Swift type has the wrong size", function);
      if (count != s.total * static_cast<size_t>(channels))
        lcv::fail(cv::Error::StsUnmatchedSizes,
                  cv::format("%zu elements, but the shape needs %zu", count, s.total * static_cast<size_t>(channels)),
                  function);
    }
    cv::Mat m(s.dims, s.sizes.data(), type);
    const size_t bytes = s.total * m.elemSize();
    if (bytes > 0) {
      if (element_size != 0) std::memcpy(m.data, elements, bytes);
      else std::memset(m.data, 0, bytes);
    }
    *out = lcv::newHandle(std::move(m));
  });
}

lcv_status lcv_mat_new_wrapping(const void *data, size_t byte_count, ptrdiff_t rows, ptrdiff_t cols, lcv_depth depth,
                                int32_t channels, ptrdiff_t bytes_per_row, void *context, void (*release)(void *),
                                lcv_mat **out) noexcept {
  return lcv::guard([&] {
    const char *function = "Mat.init(wrapping:)";
    const int type = lcv::cvType(depth, channels);
    const ptrdiff_t shape[] = {rows, cols};
    const Shape s(shape, 2, type, function);
    const size_t elementSize = CV_ELEM_SIZE1(type);
    const size_t rowBytes = static_cast<size_t>(cols) * CV_ELEM_SIZE(type);
    if (bytes_per_row < 0 || static_cast<size_t>(bytes_per_row) < rowBytes ||
        static_cast<size_t>(bytes_per_row) % elementSize != 0)
      lcv::fail(cv::Error::BadStep,
                cv::format("%td bytes per row, but a row needs %zu and elements have %zu", bytes_per_row, rowBytes,
                           elementSize),
                function);
    if (reinterpret_cast<uintptr_t>(data) % elementSize != 0)
      lcv::fail(cv::Error::StsBadArg, "The memory is not aligned for its elements", function);
    size_t needed = 0;
    if (s.total > 0 &&
        (__builtin_mul_overflow(static_cast<size_t>(rows - 1), static_cast<size_t>(bytes_per_row), &needed) ||
         __builtin_add_overflow(needed, rowBytes, &needed) || needed > byte_count))
      lcv::fail(cv::Error::StsUnmatchedSizes, cv::format("%zu bytes are too few for the matrix", byte_count), function);

    auto handle = std::make_unique<lcv_mat>();
    auto owner = std::make_unique<WrappingAllocator::Owner>(WrappingAllocator::Owner{context, release});
    const size_t steps[] = {static_cast<size_t>(bytes_per_row), static_cast<size_t>(CV_ELEM_SIZE(type))};
    cv::Mat m(2, s.sizes.data(), type, const_cast<void *>(data), steps);
    // Nothing below throws, so `release` runs only after success.
    auto *u = new cv::UMatData(&WrappingAllocator::shared());
    u->data = u->origdata = m.data;
    u->size = needed;
    u->flags |= cv::UMatData::USER_ALLOCATED;
    u->handle = owner.release();
    m.u = u;
    m.addref();
    handle->m = std::move(m);
    *out = handle.release();
  });
}

lcv_status lcv_mat_clone(const lcv_mat *m, lcv_mat **out) noexcept {
  return lcv::guard([&] { *out = lcv::newHandle(m->m.clone()); });
}

lcv_status lcv_mat_region(const lcv_mat *m, const ptrdiff_t *starts, const ptrdiff_t *ends, size_t dims,
                          lcv_mat **out) noexcept {
  return lcv::guard([&] {
    const char *function = "Mat.region";
    const cv::Mat &from = m->m;
    if (dims != static_cast<size_t>(from.dims))
      lcv::fail(cv::Error::StsBadArg, cv::format("%zu ranges, but the matrix has %d dimensions", dims, from.dims),
                function);
    std::array<int, cv::MatShape::MAX_DIMS> sizes{};
    size_t offset = 0;
    for (int i = 0; i < from.dims; ++i) {
      if (starts[i] < 0 || ends[i] < starts[i] || ends[i] > from.size[i])
        lcv::fail(cv::Error::StsOutOfRange,
                  cv::format("Range %td..<%td is outside dimension %d of size %d", starts[i], ends[i], i, from.size[i]),
                  function);
      sizes[i] = static_cast<int>(ends[i] - starts[i]);
      offset += static_cast<size_t>(starts[i]) * from.step[i];
    }
    uchar *data = from.data ? from.data + offset : nullptr;
    *out = lcv::newHandle(share(from, from.dims, sizes.data(), from.type(), data, from.step.p));
  });
}

lcv_status lcv_mat_check_region(const lcv_mat *expected, const lcv_mat *part) noexcept {
  return lcv::guard([&] {
    const char *function = "Mat.withMutableRegion";
    if (part->m.size != expected->m.size)
      lcv::fail(cv::Error::StsUnmatchedSizes, "The result must have the size of the region", function);
    if (part->m.type() != expected->m.type())
      lcv::fail(cv::Error::StsUnmatchedFormats, "The result must have the depth and channels of the image", function);
  });
}

lcv_status lcv_mat_write_region(lcv_mat *m, ptrdiff_t row, ptrdiff_t col, const lcv_mat *part) noexcept {
  return lcv::guard([&] {
    const auto &src = part->m;
    src.copyTo(m->m(cv::Rect(static_cast<int>(col), static_cast<int>(row), src.cols, src.rows)));
  });
}

lcv_status lcv_mat_reshape(const lcv_mat *m, const ptrdiff_t *shape, size_t dims, int32_t channels,
                           lcv_mat **out) noexcept {
  return lcv::guard([&] {
    const char *function = "Mat.reshaped";
    const int type = lcv::cvType(lcv::depthFromCV(m->m.depth()), channels);
    const Shape s(shape, dims, type, function);
    const size_t count = lcv_mat_element_count(m);
    if (s.total * static_cast<size_t>(channels) != count)
      lcv::fail(cv::Error::StsUnmatchedSizes,
                cv::format("The new shape has %zu elements, the matrix %zu", s.total * static_cast<size_t>(channels),
                           count),
                function);
    // Not cv::Mat::reshape: it ignores some of the requested sizes and refuses padded rows.
    const cv::Mat from = isPacked(m->m) ? m->m : m->m.clone();
    *out = lcv::newHandle(share(from, s.dims, s.sizes.data(), type, from.data, nullptr));
  });
}

void lcv_mat_free(lcv_mat *m) noexcept { delete m; }

// MARK: Exclusive ownership

bool lcv_mat_is_exclusive(const lcv_mat *m) noexcept {
  cv::UMatData *u = m->m.u;
  if (!u) return m->m.data == nullptr;
  // Adding 0 reads the count with the ordering OpenCV uses to change it, so writes that follow
  // come after everything the last other owner did.
  return u->currAllocator != &WrappingAllocator::shared() && CV_XADD(&u->refcount, 0) == 1 &&
         CV_XADD(&u->urefcount, 0) == 0;
}

lcv_status lcv_mat_make_exclusive(lcv_mat *m) noexcept {
  return lcv::guard([&] {
    lcv_mat_discard_unallocated(m);
    if (!lcv_mat_is_exclusive(m)) m->m = m->m.clone();
  });
}

void lcv_mat_discard_unallocated(lcv_mat *m) noexcept {
  if (!m->m.data && m->m.dims > 0 && m->m.total() > 0) m->m = cv::Mat();
}

size_t lcv_mat_share_count(const lcv_mat *m) noexcept {
  return m->m.u ? static_cast<size_t>(CV_XADD(&m->m.u->refcount, 0)) : 0;
}

// MARK: Outputs

namespace {

/// OpenCV sees an empty header, so it cannot keep a scalar, vector or transposed shape instead
/// of the requested one. Only the matching output may take its old allocation.
class ReusingAllocator final : public cv::MatAllocator {
 public:
  struct Spare {
    // Mat::create passes the header's own fixed-size step array to allocate(). It identifies
    // the destination even when several outputs are nested and filled in a different order.
    const size_t *step;
    cv::Mat pixels;
  };
  static thread_local std::vector<Spare> spares;

  cv::UMatData *allocate(int dims, const int *sizes, int type, void *data, size_t *step, cv::AccessFlag flags,
                         cv::UMatUsageFlags usage) const override {
    if (!data && step) {
      size_t bytes = CV_ELEM_SIZE(type);
      for (int i = dims - 1; i >= 0; --i) {
        step[i] = bytes;
        bytes *= static_cast<size_t>(sizes[i]);
      }
      for (auto &spare : spares) {
        if (spare.step != step || !spare.pixels.u || spare.pixels.u->size != bytes) continue;
        // Mat::create adds its own reference after allocate() returns.
        cv::UMatData *u = std::exchange(spare.pixels.u, nullptr);
        CV_XADD(&u->refcount, -1);
        return u;
      }
    }
    return cv::Mat::getDefaultAllocator()->allocate(dims, sizes, type, data, step, flags, usage);
  }
  bool allocate(cv::UMatData *data, cv::AccessFlag flags, cv::UMatUsageFlags usage) const override {
    return cv::Mat::getDefaultAllocator()->allocate(data, flags, usage);
  }
  // Not reached: every buffer keeps the allocator that made it.
  void deallocate(cv::UMatData *data) const override { cv::Mat::getDefaultAllocator()->deallocate(data); }

  static ReusingAllocator &shared() {
    static ReusingAllocator *const instance = new ReusingAllocator();
    return *instance;
  }
};
thread_local std::vector<ReusingAllocator::Spare> ReusingAllocator::spares;

}  // namespace

lcv_status lcv_mat_begin_output(lcv_mat *m) noexcept {
  return lcv::guard([&] {
    cv::Mat &mat = m->m;
    if (mat.dims >= 2 && mat.u && mat.data == mat.u->data && mat.total() * mat.elemSize() == mat.u->size &&
        lcv_mat_is_exclusive(m)) {
      auto &allocator = ReusingAllocator::shared();
      ReusingAllocator::spares.push_back({mat.step.p, std::move(mat)});
      mat.allocator = &allocator;
    } else {
      mat = cv::Mat();
    }
  });
}

void lcv_mat_end_output(lcv_mat *m) noexcept {
  auto &spares = ReusingAllocator::spares;
  auto it = std::find_if(spares.begin(), spares.end(), [&](const auto &s) { return s.step == m->m.step.p; });
  if (it == spares.end()) return;
  if (m->m.allocator == &ReusingAllocator::shared()) m->m.allocator = nullptr;
  spares.erase(it);  // The saved Mat releases the buffer if the output didn't use it.
}

namespace {

/// Mat::create leaves new pixels uninitialised. This sets them to 0 for a result that OpenCV may
/// fill only in part, without having to know the size and type that it chooses.
class ZeroingAllocator final : public cv::MatAllocator {
 public:
  cv::UMatData *allocate(int dims, const int *sizes, int type, void *data, size_t *step, cv::AccessFlag flags,
                         cv::UMatUsageFlags usage) const override {
    cv::UMatData *u = cv::Mat::getDefaultAllocator()->allocate(dims, sizes, type, data, step, flags, usage);
    if (u && u->data && !data) std::memset(u->data, 0, u->size);
    return u;
  }
  bool allocate(cv::UMatData *data, cv::AccessFlag flags, cv::UMatUsageFlags usage) const override {
    return cv::Mat::getDefaultAllocator()->allocate(data, flags, usage);
  }
  // Not reached: every buffer keeps the allocator that made it.
  void deallocate(cv::UMatData *data) const override { cv::Mat::getDefaultAllocator()->deallocate(data); }

  static ZeroingAllocator &shared() {
    static ZeroingAllocator *const instance = new ZeroingAllocator();
    return *instance;
  }
};

}  // namespace

void lcv_mat_begin_update(lcv_mat *m) noexcept { m->m.allocator = &ZeroingAllocator::shared(); }

void lcv_mat_end_update(lcv_mat *m) noexcept {
  if (m->m.allocator == &ZeroingAllocator::shared()) m->m.allocator = nullptr;
}

// MARK: Properties

int32_t lcv_mat_rows(const lcv_mat *m) noexcept { return m->m.rows; }
int32_t lcv_mat_cols(const lcv_mat *m) noexcept { return m->m.cols; }
size_t lcv_mat_dims(const lcv_mat *m) noexcept { return static_cast<size_t>(m->m.dims); }
ptrdiff_t lcv_mat_size(const lcv_mat *m, size_t dim) noexcept { return m->m.size[static_cast<int>(dim)]; }
ptrdiff_t lcv_mat_stride(const lcv_mat *m, size_t dim) noexcept {
  return static_cast<ptrdiff_t>(m->m.step[static_cast<int>(dim)]);
}
ptrdiff_t lcv_mat_bytes_per_row(const lcv_mat *m) noexcept {
  const cv::Mat &mat = m->m;
  const size_t packed = static_cast<size_t>(mat.cols) * mat.elemSize();
  return static_cast<ptrdiff_t>(mat.dims >= 2 ? mat.step[mat.dims - 2] : packed);
}
lcv_depth lcv_mat_depth(const lcv_mat *m) noexcept { return lcv::depthFromCV(m->m.depth()); }
int32_t lcv_mat_channels(const lcv_mat *m) noexcept { return m->m.channels(); }
size_t lcv_mat_element_count(const lcv_mat *m) noexcept {
  return m->m.empty() ? 0 : m->m.total() * static_cast<size_t>(m->m.channels());
}
void *lcv_mat_data(const lcv_mat *m) noexcept { return m->m.empty() ? nullptr : m->m.data; }
size_t lcv_mat_byte_count(const lcv_mat *m) noexcept {
  const cv::Mat &mat = m->m;
  if (mat.empty()) return 0;
  size_t last = 0;
  for (int i = 0; i < mat.dims; ++i) last += static_cast<size_t>(mat.size[i] - 1) * mat.step[i];
  return last + mat.elemSize();
}

// MARK: Elements

lcv_status lcv_mat_element(const lcv_mat *m, const ptrdiff_t *indices, size_t count, int32_t channel, lcv_depth depth,
                           size_t element_size, void **out) noexcept {
  return lcv::guard([&] {
    const char *function = "Mat.element";
    const cv::Mat &mat = m->m;
    checkElementType(mat, depth, element_size, function);
    const size_t start = offset(mat, indices, count, mat.dims, function);
    if (channel < 0 || channel >= mat.channels())
      lcv::fail(cv::Error::StsOutOfRange,
                cv::format("Channel %d is out of range, there are %d", channel, mat.channels()),
                function);
    if (mat.empty()) lcv::fail(cv::Error::StsOutOfRange, "The matrix is empty", function);
    *out = mat.data + start + static_cast<size_t>(channel) * element_size;
  });
}

lcv_status lcv_mat_row(const lcv_mat *m, const ptrdiff_t *indices, size_t count, lcv_depth depth, size_t element_size,
                       void **out, size_t *element_count) noexcept {
  return lcv::guard([&] {
    const char *function = "Mat.withRow";
    const cv::Mat &mat = m->m;
    checkElementType(mat, depth, element_size, function);
    const size_t start = offset(mat, indices, count, std::max(mat.dims - 1, 0), function);
    *out = mat.empty() ? nullptr : mat.data + start;
    *element_count =
        mat.empty() ? 0 : static_cast<size_t>(mat.dims == 0 ? 1 : mat.size[mat.dims - 1]) * mat.channels();
  });
}

lcv_status lcv_mat_copy_elements(const lcv_mat *m, lcv_depth depth, size_t element_size, void *out,
                                 size_t count) noexcept {
  return lcv::guard([&] {
    const char *function = "Mat.elements";
    checkElementType(m->m, depth, element_size, function);
    if (count != lcv_mat_element_count(m)) lcv::fail(cv::Error::StsUnmatchedSizes, "Wrong element count", function);
    auto *to = static_cast<uchar *>(out);
    forEachRow(m->m, [&](const uchar *row, size_t bytes) {
      std::memcpy(to, row, bytes);
      to += bytes;
    });
  });
}
