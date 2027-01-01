// Converts between OpenCV's C++ types and the types of the C layer.
#ifndef LCV_RUNTIME_HPP
#define LCV_RUNTIME_HPP

#include "../Internal.hpp"
#include "../include/Generated/lcv_runtime.h"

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

/// A matrix with pixels that nothing else can change. Objects such as networks return matrices
/// that still point to their own memory, and the next call would overwrite them.
/// `headers` is how many headers the caller itself holds.
inline cv::Mat owned(cv::Mat m, int headers = 1) {
  return !m.empty() && (!m.u || CV_XADD(&m.u->refcount, 0) > headers || CV_XADD(&m.u->urefcount, 0)) ? m.clone() : m;
}

/// An output of a method of an object. The handle changes only when the call succeeds.
class Output {
 public:
  explicit Output(lcv_mat *handle) : m(handle ? handle->m : cv::Mat()), handle(handle) {}
  // For a function returning a Mat by value, OpenCV chooses its own buffer. Keep the
  // caller's allocation when it fits, or take ownership of the returned pixels.
  void assign(cv::Mat value) {
    if (!m.empty() && m.type() == value.type() && m.size == value.size)
      value.copyTo(m);
    else
      m = std::move(value);
  }
  void prepare() {
    if (!handle) return;
    const int headers = 1 + (handle->m.u == m.u);
    m = owned(std::move(m), headers);
  }
  void commit() noexcept {
    if (handle) handle->m = std::move(m);
  }
  cv::Mat m;

 private:
  lcv_mat *handle;
};

/// An in/out matrix that may be left out.
inline cv::_InputOutputArray arrayOrNone(cv::Mat *m) {
  return m ? cv::_InputOutputArray(*m) : cv::_InputOutputArray();
}
inline cv::_InputOutputArray arrayOrNone(lcv_mat *handle) { return arrayOrNone(handle ? &handle->m : nullptr); }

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
  void commit() noexcept {
    for (auto &entry : pending) entry.release();
  }
};

/// `Bridge<T>::C` is the C type for T. `in` reads a borrowed value, `out` makes one that the
/// caller owns. `out` takes a local copy: it counts on holding one header of every matrix.
template <class T, class = void> struct Bridge;
template <class T> T in(const typename Bridge<T>::C &value) { return Bridge<T>::in(value); }
template <class T> typename Bridge<T>::C out(Results &results, const T &value) { return Bridge<T>::out(results, value); }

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
  static C out(Results &results, const cv::Mat &value) { return results.keep(newHandle(owned(value, 2))); }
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

/// Matrices that a call changes. Swift may still share the pixels of the ones it passed.
inline std::vector<cv::Mat> copies(const lcv_array &value) {
  auto result = in<std::vector<cv::Mat>>(value);
  for (auto &m : result) m = m.clone();
  return result;
}

}  // namespace lcv

#endif
