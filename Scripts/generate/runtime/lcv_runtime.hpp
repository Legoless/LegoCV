// Converts between OpenCV's C++ types and the types of the C layer.
#ifndef LCV_RUNTIME_HPP
#define LCV_RUNTIME_HPP

#include "../Internal.hpp"
#include "../include/Generated/lcv_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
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
inline std::vector<int> types(const lcv_array &value) {
  const auto *items = static_cast<const lcv_type *>(value.data);
  std::vector<int> result(value.count);
  std::transform(items, items + value.count, result.begin(), type);
  return result;
}

// MARK: Preconditions

/// Whether every element is an index below `count`.
inline bool indices(const cv::Mat &values, size_t count) {
  if (values.empty()) return true;
  if (values.type() != CV_32S) return false;
  return std::all_of(values.begin<int>(), values.end<int>(), [&](int i) { return i >= 0 && size_t(i) < count; });
}

/// An operand of an element-wise function: a matrix, or a scalar with four doubles.
inline const cv::Mat &operand(const lcv_mat *handle) { return mat(handle); }
template <class Scalar> cv::Mat operand(const Scalar &value) {
  static_assert(std::is_class_v<Scalar> && sizeof(Scalar) == 4 * sizeof(double));
  return cv::Mat(4, 1, CV_64F, const_cast<Scalar *>(&value)).clone();
}

/// Whether a mask is no larger than the result of broadcasting `a` and `b`. A scalar has no size.
template <class A, class B> bool maskFits(const lcv_mat *mask, const A &a, const B &b) {
  const cv::Mat &m = matOrEmpty(mask);
  auto extent = [](const auto &value, int i) {
    if constexpr (std::is_convertible_v<decltype(value), const lcv_mat *>)
      return i < mat(value).dims ? mat(value).size[mat(value).dims - 1 - i] : 1;
    else
      return 1;
  };
  for (int i = 0; i < (m.empty() ? 0 : m.dims); ++i)
    if (m.size[m.dims - 1 - i] > std::max(extent(a, i), extent(b, i))) return false;
  return true;
}

/// Whether inRange can read a value of the bound for every channel.
template <class Bound> bool boundFits(const cv::Mat &src, const Bound &bound) {
  const cv::Mat &b = operand(bound);
  return b.total() * b.channels() >= size_t(src.channels()) || src.depth() >= CV_32S || b.depth() == src.depth();
}

/// Whether randu can draw 64-bit integers. It divides by the size of the range unless the size of
/// every channel's range is a power of two, and Intel processors stop at a division by zero.
template <class Bound> bool rangeFits(const cv::Mat &dst, const Bound &low, const Bound &high) {
  const int channels = dst.channels();
  cv::Mat a, b;
  operand(low).convertTo(a, CV_64F);
  operand(high).convertTo(b, CV_64F);
  a = a.reshape(1, 1);
  b = b.reshape(1, 1);
  if (b.total() > 4 && b.total() != size_t(channels)) return false;
  if ((dst.depth() != CV_64S && dst.depth() != CV_64U) || a.empty() || b.empty()) return true;
  bool powers = true, empty = false;
  for (int i = 0; i < channels; ++i) {
    const double x = a.at<double>(i % int(a.total())), y = b.at<double>(i % int(b.total()));
    const double first = std::max(std::min(x, y), dst.depth() == CV_64U ? 0. : double(INT64_MIN));
    const double last = std::min(std::max(x, y), double(INT64_MAX));
    const double size = std::floor(last) - std::ceil(first);
    empty = empty || size < 2;
    powers = powers && last - first <= 4294967296. && (size < 2 || !(int64_t(size) & (int64_t(size) - 1)));
  }
  return powers || !empty;
}

/// Whether a contour hierarchy has an entry for every contour and no link leaves it.
inline bool links(const std::vector<cv::Vec4i> &hierarchy, size_t contours) {
  auto inside = [&](int i) { return i >= -1 && i < int(hierarchy.size()); };
  return hierarchy.size() >= contours && std::all_of(hierarchy.begin(), hierarchy.end(), [&](const cv::Vec4i &v) {
    return inside(v[0]) && inside(v[1]) && inside(v[2]) && inside(v[3]);
  });
}

/// Whether the accumulator of HoughLinesP has a row for the distance of every pixel.
inline bool distancesFit(const cv::Mat &image, double rho) {
  const int rows = cvRound(((image.cols + image.rows) * 2 + 1) / rho);
  return rows > 0 && (rows - 1) / 2 >= cvRound(std::hypot(image.cols - 1, image.rows - 1) / rho);
}

/// Whether a matrix with the ids of markers or corners can be read as `int`, or as four for a diamond.
inline bool ids(const lcv_mat *handle, int type = CV_32S) {
  return matOrEmpty(handle).empty() || matOrEmpty(handle).type() == type;
}
/// Whether every marker has four points.
inline bool quads(const std::vector<cv::Mat> &corners) {
  return std::all_of(corners.begin(), corners.end(), [](const cv::Mat &m) { return m.total() * m.channels() == 8; });
}
/// Whether the markers of a cv::aruco::Dictionary have enough bytes for their size.
template <class Dictionary> bool complete(const Dictionary &value) {
  return !value.bytesList.rows || size_t(value.bytesList.cols) * 8 >= size_t(value.markerSize) * value.markerSize;
}

/// Whether every mask is empty or has the size of its image.
inline bool sizesFit(const std::vector<cv::Mat> &masks, const std::vector<cv::Mat> &images) {
  if (masks.empty()) return true;
  return masks.size() == images.size() && std::equal(masks.begin(), masks.end(), images.begin(),
      [](const cv::Mat &mask, const cv::Mat &image) { return mask.empty() || mask.size == image.size; });
}

/// Whether the matches to draw have a mask and refer to existing keypoints.
inline bool matchesFit(const std::vector<std::vector<cv::DMatch>> &matches, const std::vector<std::vector<char>> &masks,
                       size_t query, size_t train) {
  for (size_t i = 0; i < matches.size(); ++i) {
    if (!masks.empty() && (i >= masks.size() || masks[i].size() < matches[i].size())) return false;
    for (size_t j = 0; j < matches[i].size(); ++j) {
      const cv::DMatch &match = matches[i][j];
      const bool inside = match.queryIdx >= 0 && size_t(match.queryIdx) < query && match.trainIdx >= 0 &&
                          size_t(match.trainIdx) < train;
      if (!inside && (masks.empty() || masks[i][j])) return false;
    }
  }
  return true;
}

/// OpenCV checks a flat list of matches itself.
inline bool matchesFit(const std::vector<cv::DMatch> &, const std::vector<char> &, size_t, size_t) { return true; }

/// Whether a file can be created. A cv::ANNIndex that failed to do so crashes when it is used again.
inline bool writable(const std::string &path) { return std::ofstream(path, std::ios::app).good(); }

/// What cv::flann::Index keeps in protected members. A search needs an index and queries of its width.
template <class Index> struct SearchIndex : Index {
  static bool built(const Index &object) { return object.*&SearchIndex::index; }
  static int columns(const Index &object) { return (object.*&SearchIndex::features_clone).cols; }
};

/// What cv::Subdiv2D keeps in protected members. An edge number contains its rotation.
template <class Subdiv> struct Subdivision : Subdiv {
  static bool edge(const Subdiv &object, int edge) { return size_t(edge >> 2) < (object.*&Subdivision::qedges).size(); }
  static bool vertex(const Subdiv &object, int vertex) { return size_t(vertex) < (object.*&Subdivision::vtx).size(); }
};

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
  /// Structures that were started and not ended. OpenCV can't even be destroyed after ending one too many.
  size_t structures = 0;
  void invalidate() {
    ++*revision;
    structures = 0;
  }
};
/// The length of the vectors in a cv::ANNIndex, which doesn't check a query's length.
struct SearchDimension {
  int dimension = 0;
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

/// FLANN's Hamming distance reads whole blocks of 16 bytes on arm64, and its hash table takes 20 bits from
/// every row. Zeros at the end of each row give it enough to read and don't change a distance.
template <class Features> void padDescriptors(Features &image) {
  const int rest = image.descriptors.cols % 16;
  if (image.descriptors.empty() || image.descriptors.depth() != CV_8U || rest == 0) return;
  cv::UMat padded;
  cv::copyMakeBorder(image.descriptors, padded, 0, 0, 0, 16 - rest, cv::BORDER_CONSTANT);
  image.descriptors = padded;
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

/// The exposure functions read the times as Float and take the planes of every image without checking.
inline bool validExposures(const std::vector<cv::Mat> &images, const cv::Mat &times) {
  return times.type() == CV_32F && times.dims <= 2 && times.total() == images.size() && !images.empty() &&
         std::none_of(images.begin(), images.end(), [](const cv::Mat &image) { return image.empty(); });
}

/// The calibrations step through the pixels of an image as if its rows had no padding.
inline void removePadding(std::vector<cv::Mat> &images) {
  for (auto &image : images)
    if (!image.isContinuous()) image = image.clone();
}

/// cv::AlignMTB halves images of bytes until the larger side is 1 and needs at least one level.
inline bool validAlignment(const cv::Mat &image, int maxBits) {
  return image.depth() == CV_8U && std::max(image.rows, image.cols) > 1 && maxBits > 0;
}

/// Non-local means keeps the distance of two template windows in an int and looks up its weight with it.
inline bool validWindows(const cv::Mat &image, int templateSize, int searchSize, int norm = cv::NORM_L2) {
  if (templateSize < 0 || searchSize < 0) return false;
  const double side = templateSize / 2 * 2 + 1, top = image.depth() == CV_16U ? 65535 : 255;
  return side * side * image.channels() * (norm == cv::NORM_L2 ? top * top : top) <= INT_MAX;
}

/// The normalized convolution adds up the differences along each row and column and looks for the first
/// pixel that is farther than its radius from the start. If there is none it reads outside of its sums.
/// This follows cv::Domain_Filter in photo/src/npr.hpp, including the rounding to Float.
inline bool fitsConvolution(const cv::Mat &image, float spatial, float range) {
  cv::Mat pixels;
  image.convertTo(pixels, CV_32F, 1.0 / 255.0);
  const float sigma = float(spatial * std::sqrt(3.0) * 4 / std::sqrt(63.0)), scale = spatial / range;
  const float end = 1 + float(std::sqrt(3.0)) * sigma;
  const int channels = pixels.channels();
  const auto reaches = [&](const float *values, int count, size_t step) {
    float position = 1;
    for (int i = 1; i < count && !(position > end); ++i, values += step) {
      float difference = 0;
      for (int c = 0; c < channels; ++c) difference += std::abs(values[step + c] - values[c]);
      position += 1 + difference * scale;
    }
    return position > end;
  };
  for (int y = 0; y < pixels.rows; ++y)
    if (!reaches(pixels.ptr<float>(y), pixels.cols, channels)) return false;
  for (int x = 0; x < pixels.cols; ++x)
    if (!reaches(pixels.ptr<float>() + x * channels, pixels.rows, pixels.step1())) return false;
  return true;
}

/// A stored color model evaluates its polynomials with one Double more than the degree in the file.
inline bool validCurve(const cv::FileNode &linear, std::initializer_list<const char *> names, bool logarithmic) {
  for (const char *name : names) {
    const cv::FileNode node = logarithmic ? linear[name]["p"] : linear[name];
    if (!node.isMap() || !node["deg"].isInt() || !node["p"].isMap()) return false;
    const int degree = node["deg"];
    cv::Mat values;
    node["p"] >> values;
    if (degree < 0 || values.type() != CV_64F || values.dims != 2 || values.cols != 1 ||
        values.rows - 1 != degree) return false;
  }
  return true;
}

/// The rotation warpers write a map from the first to the last row and column of the projected image.
/// If an edge is at infinity the size overflows, and the map is smaller than the area that they write.
template <class Warper> bool projects(Warper &warper, cv::Size size, const cv::Mat &K, const cv::Mat &R) {
  if (size.width <= 0 || size.height <= 0) return false;
  const cv::Rect area = warper.warpRoi(size, K, R);  // checks the types of K and R
  if (cv::determinant(K) == 0 || cv::determinant(R) == 0) return false;
  return !area.empty() && area.x > INT_MIN + 1 && area.y > INT_MIN + 1;
}

/// A rectangle constructed from crossed corners represents the gap instead of an intersection.
/// A shared boundary is a valid result, but cannot hold a cropped frame.
inline bool commonArea(const std::vector<cv::Point> &corners, const std::vector<cv::Size> &sizes, bool allowTouching) {
  if (corners.empty() || corners.size() != sizes.size()) return false;
  int left = INT_MIN, top = INT_MIN, right = INT_MAX, bottom = INT_MAX;
  for (size_t i = 0; i < corners.size(); ++i) {
    const auto &p = corners[i];
    const auto &s = sizes[i];
    if (s.width < 0 || s.height < 0 || p.x > INT_MAX - s.width || p.y > INT_MAX - s.height) return false;
    left = std::max(left, p.x);
    top = std::max(top, p.y);
    right = std::min(right, p.x + s.width);
    bottom = std::min(bottom, p.y + s.height);
  }
  return allowTouching ? left <= right && top <= bottom : left < right && top < bottom;
}

/// cv::Stitcher::composePanorama wants one replacement for each image it kept, but looks them up with the
/// numbers of the original images. It reads behind the end of its list if it left out an earlier one.
/// It also places the replacements by the sizes of the original images.
inline bool replacesComponent(const std::vector<cv::Mat> &images, const std::vector<int> &component,
                              const std::vector<cv::Size> &sizes) {
  return images.size() == component.size() && std::all_of(component.begin(), component.end(), [&](int i) {
    return i >= 0 && size_t(i) < images.size() && images[i].size() == sizes.at(i);
  });
}

template <class Image> bool areBytes(const std::vector<Image> &images) {
  return std::all_of(images.begin(), images.end(), [](const Image &image) { return image.empty() || image.depth() == CV_8U; });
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
