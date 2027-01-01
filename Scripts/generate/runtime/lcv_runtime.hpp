// Converts between OpenCV's C++ types and the types of the C layer.
#ifndef LCV_RUNTIME_HPP
#define LCV_RUNTIME_HPP

#include "../Internal.hpp"
#include "../include/Generated/lcv_runtime.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>

namespace lcv {

// MARK: Matrices

inline const cv::Mat &mat(const lcv_mat *handle) {
  if (!handle) fail(cv::Error::StsNullPtr, "The matrix is missing", "");
  return handle->m;
}
inline const cv::Mat &matOrEmpty(const lcv_mat *handle) {
  static const cv::Mat empty;
  return handle ? handle->m : empty;
}

/// Mat.withOutputHandle presents an empty header. When begin_output supplied an
/// allocator, copy into the reusable destination. Otherwise take the returned header
/// directly. The shared Swift helper detaches pixels still held by an object.
inline void assign(lcv_mat *destination, cv::Mat result) {
  if (destination->m.allocator)
    result.copyTo(destination->m);
  else
    destination->m = std::move(result);
}

/// A returned UMat can be a view into an object's working storage.
inline void assign(lcv_mat *destination, const cv::UMat &result) {
  result.copyTo(destination->m);
}

/// A null in/out argument requests noArray(), which differs from an empty Mat.
inline cv::_InputOutputArray arrayOrNone(lcv_mat *handle) {
  return handle ? cv::_InputOutputArray(handle->m) : cv::_InputOutputArray();
}

/// OpenCV's depth code, or -1 for "the same as the input".
inline int depth(int32_t value) { return value < 0 ? -1 : cvDepth(static_cast<lcv_depth>(value)); }
inline int32_t depthToC(int depth) { return depth < 0 ? -1 : depthFromCV(depth); }
inline int type(lcv_type value) { return cvType(value.depth, value.channels); }

// MARK: Objects

/// Counts handles for the memory tests.
struct Counted {
  Counted() noexcept { ++balance; }
  ~Counted() { --balance; }
  Counted(const Counted &) = delete;
  Counted &operator=(const Counted &) = delete;
};

/// A FileNode borrows FileStorage::Impl. A node keeps the storage alive, including when
/// reached through another node. Explicit release and reopen invalidate all older nodes.
struct StorageOwner {
  std::shared_ptr<size_t> revision = std::make_shared<size_t>(0);
  void invalidate() { ++*revision; }
};
struct NodeOwner {
  cv::Ptr<cv::FileStorage> owner;
  std::shared_ptr<size_t> revision;
  size_t created = 0;

  void retain(const StorageOwner &storage, const cv::Ptr<cv::FileStorage> &object) {
    owner = object;
    revision = storage.revision;
    created = *revision;
  }
  void validate() const {
    if (revision && created != *revision)
      fail(cv::Error::StsBadArg, "The file storage was closed or reopened", "FileNode");
  }
};

/// The handle struct for a class. Generated headers define it for every class.
template <class T> struct Handle;
template <class T> using HandleOf = typename Handle<T>::type;

/// The object behind a handle. Fails if it is of another class.
template <class T> cv::Ptr<T> ptr(const HandleOf<T> *handle) {
  if (!handle) return {};
  if constexpr (std::is_base_of_v<NodeOwner, HandleOf<T>>) handle->validate();
  using Root = typename decltype(handle->object)::element_type;
  if constexpr (std::is_same_v<Root, T>) {
    return handle->object;
  } else if constexpr (std::is_polymorphic_v<Root>) {
    auto object = std::dynamic_pointer_cast<T>(handle->object);
    if (!object) fail(cv::Error::StsBadArg, "The object is of another class", "");
    return object;
  } else {
    return std::static_pointer_cast<T>(handle->object);
  }
}
/// The handle keeps the object alive.
template <class T> T &ref(const HandleOf<T> *handle) {
  auto object = ptr<T>(handle);
  if (!object) fail(cv::Error::StsNullPtr, "The object is missing", "");
  return *object;
}
/// The arena retains the original handles. Each copy shares the capture backend.
template <class T> std::vector<T> objectCopies(const lcv_array &value) {
  const auto *handles = static_cast<HandleOf<T> *const *>(value.data);
  std::vector<T> result;
  result.reserve(value.count);
  for (size_t i = 0; i < value.count; ++i) result.push_back(ref<T>(handles[i]));
  return result;
}

template <class T> HandleOf<T> *newObject(cv::Ptr<T> object) {
  if (!object) fail(cv::Error::StsNullPtr, "OpenCV returned no object", "");
  auto handle = std::make_unique<HandleOf<T>>();
  handle->object = std::move(object);
  return handle.release();
}

/// Checks that a method returns its own object, and not a copy, when it compiles.
template <class T, class R> void returnsItself(R &&) {
  static_assert(std::is_lvalue_reference_v<R> && std::is_base_of_v<std::decay_t<R>, T>);
}

// MARK: Values

/// Until *all* conversions succeed, retain each allocation made for a return value. This
/// includes every inner array and handle of a vector, even if a later conversion throws.
class Results {
  using Entry = std::unique_ptr<void, void (*)(void *)>;
  std::vector<Entry> pending;
  std::vector<lcv_mat *> matrixHandles;

 public:
  template <class T> T *keep(T *object) {
    Entry entry(object, [](void *p) { delete static_cast<T *>(p); });
    pending.push_back(std::move(entry));
    return object;
  }
  template <class T> T *array(size_t count) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (!count) return nullptr;
    if (count > std::numeric_limits<size_t>::max() / sizeof(T)) throw std::bad_alloc();
    auto *items = static_cast<T *>(std::malloc(count * sizeof(T)));
    if (!items) throw std::bad_alloc();
    ++balance;
    Entry entry(items, lcv_free);
    pending.push_back(std::move(entry));
    return items;
  }
  lcv_mat *matrix(const cv::Mat &value) {
    auto *handle = keep(newHandle(value));
    matrixHandles.push_back(handle);
    return handle;
  }
  lcv_array matrices(const std::vector<cv::Mat> &value) {
    // copyOut handles failure within this vector. Reserve first so taking ownership of
    // the completed vector and each of its handles cannot fail.
    pending.reserve(pending.size() + value.size() + 1);
    matrixHandles.reserve(matrixHandles.size() + value.size());
    lcv_mat **items = nullptr;
    size_t count = 0;
    copyOut(value, &items, &count);
    pending.emplace_back(items, lcv_free);
    for (size_t i = 0; i < count; ++i) {
      pending.emplace_back(items[i], [](void *p) { lcv_mat_free(static_cast<lcv_mat *>(p)); });
      matrixHandles.push_back(items[i]);
    }
    return {items, count};
  }
  void commit() {
    // A nested result or a tuple can contain more handles than Swift can adopt in
    // one Mat.makeArray call. Complete all potentially throwing copies while the
    // entire result still has an owner. A failure here rolls back every allocation.
    for (auto *handle : matrixHandles)
      if (!lcv_mat_is_exclusive(handle)) handle->m = handle->m.clone();
    for (auto &entry : pending) entry.release();
  }
};

/// `Bridge<T>::C` is the C type for T. `in` reads a borrowed value, `out` makes one that the
/// caller owns. Move composite results into take() to drop their temporary headers
/// before Results::commit checks for pixels still owned elsewhere.
template <class T, class = void> struct Bridge;
template <class T> T in(const typename Bridge<T>::C &value) { return Bridge<T>::in(value); }
template <class T> typename Bridge<T>::C out(Results &results, const T &value) { return Bridge<T>::out(results, value); }
template <class T> typename Bridge<T>::C take(Results &results, T value) { return Bridge<T>::out(results, value); }

template <class T> struct Bridge<T, std::enable_if_t<std::is_arithmetic_v<T>>> {
  using C = std::conditional_t<std::is_same_v<T, char>, uint8_t, T>;
  static T in(C value) { return static_cast<T>(value); }
  static C out(Results &, T value) { return static_cast<C>(value); }
};

template <class T> struct Bridge<T, std::enable_if_t<std::is_enum_v<T>>> {
  using C = int32_t;
  static T in(C value) { return static_cast<T>(value); }
  static C out(Results &, T value) { return static_cast<C>(value); }
};

template <class T> struct Bridge<std::vector<T>> {
  using C = lcv_array;
  static std::vector<T> in(const C &value) {
    const auto *items = static_cast<const typename Bridge<T>::C *>(value.data);
    std::vector<T> result;
    result.reserve(value.count);
    for (size_t i = 0; i < value.count; ++i) result.push_back(Bridge<T>::in(items[i]));
    return result;
  }
  static C out(Results &results, const std::vector<T> &value) {
    auto *items = results.array<typename Bridge<T>::C>(value.size());
    for (size_t i = 0; i < value.size(); ++i) items[i] = Bridge<T>::out(results, value[i]);
    return {items, value.size()};
  }
};

template <> struct Bridge<std::vector<cv::Mat>> {
  using C = lcv_array;
  static std::vector<cv::Mat> in(const C &value) {
    return mats(static_cast<const lcv_mat *const *>(value.data), value.count);
  }
  static C out(Results &results, const std::vector<cv::Mat> &value) { return results.matrices(value); }
};

template <> struct Bridge<std::string> {
  using C = lcv_array;
  static std::string in(const C &value) {
    return value.count ? std::string(static_cast<const char *>(value.data), value.count) : std::string();
  }
  static C out(Results &results, const std::string &value) {
    auto *bytes = results.array<uint8_t>(value.size());
    if (bytes) std::memcpy(bytes, value.data(), value.size());
    return {bytes, value.size()};
  }
};

template <> struct Bridge<cv::Mat> {
  using C = lcv_mat *;
  static cv::Mat in(const C &value) { return mat(value); }
  static C out(Results &results, const cv::Mat &value) { return results.matrix(value); }
};

// Swift uses Mat for CPU-backed UMat too. A temporary getUMat/getMat view can
// outlive its owner (seam finders keep images and masks). Copy in both directions
// so neither an in/out vector nor a descriptor field shares writable storage.
template <> struct Bridge<cv::UMat> {
  using C = lcv_mat *;
  static cv::UMat in(const lcv_mat *value) {
    cv::UMat result;
    if (value) mat(value).copyTo(result);  // null requests the default empty mask
    return result;
  }
  static C out(Results &results, const cv::UMat &value) {
    cv::Mat result;
    value.copyTo(result);
    return results.matrix(result);
  }
};

template <class T> struct Bridge<cv::Ptr<T>> {
  using C = HandleOf<T> *;
  static cv::Ptr<T> in(const C &value) { return ptr<T>(value); }
  static C out(Results &results, const cv::Ptr<T> &value) { return results.keep(newObject(value)); }
};

template <> struct Bridge<cv::MatShape> {
  using C = lcv_core_MatShape;
  static_assert(sizeof(C::size) / sizeof(int32_t) == cv::MatShape::MAX_DIMS);

  static cv::MatShape in(const C &value) {
    CV_Assert(value.dims <= cv::MatShape::MAX_DIMS);
    if (value.dims < 0) return {};
    if (value.dims == 0) return cv::MatShape::scalar();
    return cv::MatShape(static_cast<size_t>(value.dims), value.size, static_cast<cv::DataLayout>(value.layout), value.C);
  }
  static C out(Results &, const cv::MatShape &value) {
    C result{value.dims, value.layout, value.C, {}};
    for (int i = 0; i < value.dims; ++i) result.size[i] = value.p[i];
    return result;
  }
};

/// Animation encoders use the first frame's layout for later frames. WebP
/// also assumes that a four-channel frame has no padding between rows.
inline void prepareFrames(std::vector<cv::Mat> &frames) {
  for (auto &frame : frames) {
    CV_Assert(!frame.empty() && frame.dims == 2);
    CV_Assert(frame.size() == frames.front().size() && frame.type() == frames.front().type());
    CV_Assert(frame.channels() == 1 || frame.channels() == 3 || frame.channels() == 4);
    if (!frame.isContinuous()) frame = frame.clone();
  }
}

/// OpenCV forwards multiple GIF, PNG and WebP pages to its animation encoder.
/// TIFF handles each page separately and permits different shapes and types.
inline void preparePages(const std::string &name, std::vector<cv::Mat> &pages) {
  const auto dot = name.find_last_of('.');
  if (pages.size() < 2 || dot == std::string::npos) return;
  const auto suffix = cv::toLowerCase(name.substr(dot + 1));
  // findEncoder stops at the first non-alphanumeric character in the suffix.
  const auto ext = suffix.substr(0, suffix.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789"));
  if (ext == "gif" || ext == "png" || ext == "apng" || ext == "webp") prepareFrames(pages);
}

/// One descriptor row per keypoint. The matcher uses row indices as unchecked
/// offsets into the keypoint vector when estimating the homography.
template <class Features> bool validDescriptors(const Features &image) {
  if (image.descriptors.empty()) return image.keypoints.empty();
  return size_t(image.descriptors.rows) == image.keypoints.size();
}

/// The bundle adjuster allocates its residual matrix from num_inliers but
/// writes one residual for every set mask entry, using the match indices.
template <class Features, class Pair>
bool validCorrespondences(const std::vector<Features> &images, const std::vector<Pair> &pairs, double threshold) {
  for (size_t i = 0; i < images.size(); ++i) {
    for (size_t j = i + 1; j < images.size(); ++j) {
      const auto &pair = pairs[i * images.size() + j];
      if (pair.confidence <= threshold) continue;
      if (pair.inliers_mask.size() != pair.matches.size()) return false;
      int count = 0;
      for (size_t k = 0; k < pair.matches.size(); ++k) {
        if (!pair.inliers_mask[k]) continue;
        const auto &match = pair.matches[k];
        if (size_t(match.queryIdx) >= images[i].keypoints.size() ||
            size_t(match.trainIdx) >= images[j].keypoints.size()) return false;
        ++count;
      }
      if (count != pair.num_inliers) return false;
    }
  }
  return true;
}

/// Stitching indexes corresponding masks without checking the length or pixel layout.
template <class Image> bool validMasks(const std::vector<Image> &images, const std::vector<Image> &masks) {
  if (images.size() != masks.size()) return false;
  for (size_t i = 0; i < images.size(); ++i)
    if (images[i].empty() || masks[i].type() != CV_8U || masks[i].size() != images[i].size()) return false;
  return true;
}

/// Matrices that a call changes. Swift may still share the pixels of the ones it passed.
inline std::vector<cv::Mat> copies(const lcv_array &value) {
  auto result = in<std::vector<cv::Mat>>(value);
  for (auto &m : result) m = m.clone();
  return result;
}

}  // namespace lcv

#endif
