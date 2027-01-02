// Searches with cv::flann::Index. OpenCV reads parameters, coordinates and saved files without checking them.
#pragma once

#include "lcv_runtime.hpp"
#include <opencv2/flann/miniflann.hpp>
#include <opencv2/flann/params.h>

#include <array>
#include <cfloat>
#include <sstream>

namespace lcv {

/// Stops a search or the construction of an index before OpenCV reads the argument.
inline void requireSearch(bool valid, const std::string &message) {
  if (!valid) fail(cv::Error::StsBadArg, message, "cv::flann::Index");
}

/// A parameter of an index or a search. A number stored with another type throws, as it does in OpenCV.
template <class T> T searchParameter(const cv::flann::IndexParams &params, const char *name, T missing) {
  const auto &values = *static_cast<const cvflann::IndexParams *>(params.params);
  if constexpr (std::is_enum_v<T>) {
    // OpenCV's copy of the type information for an enum can differ from the one here, and a cast compares them.
    const auto found = values.find(name);
    if (found == values.end()) return missing;
    std::stringstream text;
    int value = missing;
    text << found->second;
    text >> value;
    return T(value);
  } else {
    return cvflann::get_param(values, name, missing);
  }
}

// MARK: Coordinates

/// OpenCV 5.1 LSH reads a whole word even for shorter keys. The NEON
/// Hamming loop reads 16-byte blocks without a scalar tail.
inline bool flannFeatures(const cv::Mat &features) {
  if (features.empty() || features.type() != CV_8U) return true;
#if defined(__ARM_NEON)
  return features.cols % 16 == 0;
#else
  return size_t(features.cols) >= sizeof(size_t);
#endif
}

/// The largest useful value of `eps`. It multiplies squared distances.
constexpr float largestSearchError = 1e6f;

/// Trees are built and pruned with sums of squared differences, stored as float. NaN breaks their ordering, and
/// an infinite sum drops neighbors. Within this limit the sums over all features stay finite, even times `eps`.
inline void requireCoordinates(const cv::Mat &values, const cv::Mat &features) {
  if (values.type() != CV_32F) return;
  const float limit = std::sqrt(FLT_MAX / (4 * std::max(float(features.total()), 1.f) * (1 + largestSearchError)));
  bool valid = true;
  for (int y = 0; valid && y < values.rows; ++y) {
    const float *row = values.ptr<float>(y);
    valid = std::all_of(row, row + values.cols, [&](float value) { return std::abs(value) <= limit; });
  }
  if (!valid) requireSearch(false, cv::format("The vectors need finite values no larger than %g", limit));
}
inline void requireFeatures(const cv::Mat &features) {
  requireSearch(!features.empty() && features.dims == 2, "The index needs a matrix with one vector in each row");
  requireSearch(flannFeatures(features), "Binary vectors need a multiple of 16 bytes, or at least 8 on Intel");
  requireCoordinates(features, features);
}
inline void requireQuery(const cv::Mat &query, const cv::Mat &features) {
  requireSearch(query.dims == 2 && query.cols == features.cols && query.type() == features.type(),
                "The query needs the width and type of the vectors in the index");
  requireCoordinates(query, features);
}
inline void requireSearchParameters(const cv::flann::IndexParams &params) {
  const float error = searchParameter(params, "eps", 0.f);
  requireSearch(error >= 0 && error <= largestSearchError, "eps needs a value from 0 to 1000000");
}

// MARK: Parameters

/// Each tree keeps its own list of all features.
constexpr int mostTrees = 1024;
/// Each inner node allocates this many children.
constexpr int mostBranches = 65536;

inline bool within(int value, int least, int most) { return value >= least && value <= most; }

/// LSH visits every bucket whose key differs in up to `level` bits, and keeps one bit for each possible key.
inline bool lshFits(int tables, int key, int level, int columns) {
  if (!within(tables, 1, mostTrees) || !within(key, 1, std::min(columns, 4) * CHAR_BIT) || level < 0) return false;
  double visited = 0, combinations = 1;
  for (int bits = 0; bits <= std::min(key, level); ++bits) {
    visited += combinations;
    combinations = combinations * (key - bits) / (bits + 1);
  }
  return visited <= 1 << 20 && double(tables) * std::exp2(key - 3) <= 1 << 30;
}

/// The number of rows in the largest group at distance zero from each other. Tiny differences vanish when squared.
inline int identicalFeatures(const cv::Mat &features) {
  cv::Mat rows = features.clone();
  if (rows.type() == CV_32F)
    std::for_each(rows.begin<float>(), rows.end<float>(), [](float &value) { if (std::abs(value) < 1e-15f) value = 0; });
  const size_t width = size_t(rows.cols) * rows.elemSize();
  std::vector<const uchar *> order;
  for (int y = 0; y < rows.rows; ++y) order.push_back(rows.ptr(y));
  std::sort(order.begin(), order.end(), [&](const uchar *a, const uchar *b) { return std::memcmp(a, b, width) < 0; });
  int largest = 1, run = 1;
  for (size_t i = 1; i < order.size(); ++i) {
    run = std::memcmp(order[i - 1], order[i], width) ? 1 : run + 1;
    largest = std::max(largest, run);
  }
  return largest;
}

inline void requireIndexParameters(const cv::Mat &features, const cv::flann::IndexParams &params) {
  using namespace cvflann;
  const auto algorithm = searchParameter(params, "algorithm", FLANN_INDEX_LINEAR);
  const auto integer = [&](const char *name, int missing) { return searchParameter(params, name, missing); };
  const auto trees = [&](int missing) {
    requireSearch(within(integer("trees", missing), 1, mostTrees), cv::format("trees needs a value from 1 to %d", mostTrees));
  };
  const auto branching = [&] {
    requireSearch(within(integer("branching", 32), 2, mostBranches),
                  cv::format("branching needs a value from 2 to %d", mostBranches));
  };
  const auto share = [&](const char *name, float missing, bool weight) {
    const float value = searchParameter(params, name, missing);
    requireSearch(weight ? value >= 0 && value <= FLT_MAX : value > 0 && value <= 1,
                  std::string(name) + (weight ? " needs a finite value of at least 0" : " needs a value above 0 and up to 1"));
  };
  switch (algorithm) {
  case FLANN_INDEX_KDTREE: trees(4); break;
  case FLANN_INDEX_KMEANS:
    trees(1);
    branching();
    break;
  case FLANN_INDEX_COMPOSITE:
    trees(4);
    branching();
    break;
  case FLANN_INDEX_KDTREE_SINGLE: {
    const int width = integer("dim", -1);
    requireSearch(width <= 0 || width == features.cols, "dim needs to be the width of the vectors");
    requireSearch(integer("leaf_max_size", 10) > 0, "leaf_max_size needs a value of at least 1");
    break;
  }
  case FLANN_INDEX_HIERARCHICAL: {
    trees(4);
    branching();
    const int leaf = integer("leaf_size", 100);
    requireSearch(leaf > 0, "leaf_size needs a value of at least 1");
    // These two pick the same center again when all the points are equal, and then split that group forever.
    const auto centers = searchParameter(params, "centers_init", FLANN_CENTERS_RANDOM);
    if (centers == FLANN_CENTERS_KMEANSPP || centers == FLANN_CENTERS_GROUPWISE)
      requireSearch(identicalFeatures(features) < leaf,
                    "These initial centers need fewer equal vectors than leaf_size. Use random or Gonzales centers");
    break;
  }
  case FLANN_INDEX_LSH:
    requireSearch(lshFits(integer("table_number", 12), integer("key_size", 20), integer("multi_probe_level", 2), features.cols),
                  "The LSH tables need 1 to 32 bits for each key, no more than the vectors have, and a smaller table count, "
                  "key size or probe level if they would fill more than 1 GB or visit more than 1048576 buckets");
    break;
  case FLANN_INDEX_AUTOTUNED:
    share("target_precision", 0.8f, false);
    share("build_weight", 0.01f, true);
    share("memory_weight", 0, true);
    share("sample_fraction", 0.1f, false);
    break;
  default: break;
  }
}

// MARK: Saved indexes

/// Reads a file from cv::flann::Index::save before OpenCV does. OpenCV follows the offsets, counts and indices in it
/// without checking them. The structs here repeat the layout of the private ones that OpenCV writes.
class SavedIndex {
public:
  /// Whether the file exists and belongs to vectors with this count, width and type.
  bool matches = false;
  int algorithm = cvflann::FLANN_INDEX_LINEAR;
  /// The table count, key size and probe level of an LSH index.
  std::array<int, 3> lsh{};

  SavedIndex(const std::string &path, const cv::Mat &features) : rows(features.rows), columns(features.cols) {
    stream.open(path, std::ios::binary | std::ios::ate);
    if (!stream) return;
    left = std::streamoff(stream.tellg());
    stream.seekg(0);
    struct {
      char signature[16], version[16];
      int depth, algorithm;
      size_t rows, columns;
    } header;
    read(header);
    require(!std::memcmp(header.signature, "FLANN_INDEX", 12));
    algorithm = header.algorithm;
    const bool binary = header.depth == cvflann::FLANN_UINT8;
    if (header.rows != size_t(rows) || header.columns != size_t(columns) ||
        features.type() != (binary ? CV_8U : CV_32F) || !(binary || header.depth == cvflann::FLANN_FLOAT32))
      return;
    const int distance = integer();
    require(binary ? distance == cvflann::FLANN_DIST_HAMMING
                   : distance == cvflann::FLANN_DIST_L2 || distance == cvflann::FLANN_DIST_L1);
    centerSize = size_t(columns) * (binary ? sizeof(uchar) : sizeof(float));
    readIndex(algorithm, binary);
    matches = true;
  }

private:
  /// Deeper trees overflow the stack when OpenCV reads them. Balanced ones have a few dozen levels.
  static constexpr int deepest = 1000;
  const int rows, columns;
  std::ifstream stream;
  std::streamoff left = 0;
  size_t centerSize = 0;
  int branching = 0;

  static void require(bool valid) { requireSearch(valid, "The saved FLANN index is damaged or incomplete"); }
  template <class T> void read(T &value) {
    skipCount(sizeof(T));
    require(bool(stream.read(reinterpret_cast<char *>(&value), sizeof(T))));
  }
  int integer() {
    int value;
    read(value);
    return value;
  }
  void skipCount(size_t size) {
    require(size <= size_t(left));
    left -= std::streamoff(size);
  }
  void skip(size_t size) {
    skipCount(size);
    require(bool(stream.seekg(std::streamoff(size), std::ios::cur)));
  }
  static bool below(int value, int count) { return value >= 0 && value < count; }
  /// A list with one row number for each vector.
  void readOrder() {
    std::vector<int> order(static_cast<size_t>(rows));
    const size_t size = order.size() * sizeof(int);
    skipCount(size);
    require(bool(stream.read(reinterpret_cast<char *>(order.data()), std::streamsize(size))));
    require(std::all_of(order.begin(), order.end(), [&](int row) { return below(row, rows); }));
  }

  /// A copy of the vectors.
  void readVectors(size_t size) {
    struct {
      size_t rows, columns, stride;
      void *data;
    } stored;
    read(stored);
    require(stored.rows == size_t(rows) && stored.columns == size_t(columns) && stored.stride == size_t(columns));
    skip(stored.rows * stored.columns * size);
  }

  void readIndex(int kind, bool binary) {
    using namespace cvflann;
    switch (kind) {
    case FLANN_INDEX_LINEAR: break;
    case FLANN_INDEX_KDTREE: readForest(); break;
    case FLANN_INDEX_KMEANS: readMeans(); break;
    case FLANN_INDEX_COMPOSITE:
      readMeans();
      readForest();
      break;
    case FLANN_INDEX_KDTREE_SINGLE: readTree(); break;
    case FLANN_INDEX_HIERARCHICAL: readClusters(); break;
    case FLANN_INDEX_LSH: {
      read(lsh);
      require(binary && lshFits(lsh[0], lsh[1], lsh[2], columns));
      readVectors(sizeof(uchar));
      break;
    }
    case FLANN_INDEX_AUTOTUNED: {
      const int best = integer();
      require(best == FLANN_INDEX_LINEAR || best == FLANN_INDEX_KDTREE || best == FLANN_INDEX_KMEANS);
      readIndex(best, binary);
      integer();
      break;
    }
    default: require(false);
    }
  }

  void readForest() {
    const int trees = integer();
    require(within(trees, 1, mostTrees));
    for (int i = 0; i < trees; ++i) readSplit(0);
  }
  void readSplit(int depth) {
    struct {
      int feature;
      float value;
      void *children[2];
    } node;
    require(depth < deepest);
    read(node);
    const bool leaf = !node.children[0] && !node.children[1];
    require(below(node.feature, leaf ? rows : columns));
    for (void *child : node.children)
      if (child) readSplit(depth + 1);
  }

  void readTree() {
    size_t count, width, size;
    unsigned char reordered;
    read(count);
    read(width);
    read(size);
    require(count == size_t(rows) && width == size_t(columns) && size == width);
    skip(size * 2 * sizeof(float));
    read(reordered);
    require(reordered <= 1);
    integer();
    read(size);
    require(size == count);
    readOrder();
    if (reordered) readVectors(sizeof(float));
    readInterval(0);
  }
  void readInterval(int depth) {
    struct {
      int left, right, feature;
      float low, high;
      void *children[2];
    } node;
    require(depth < deepest);
    read(node);
    if (!node.children[0] && !node.children[1]) {
      require(node.left >= 0 && node.left <= node.right && node.right <= rows);
    } else {
      require(node.children[0] && node.children[1] && below(node.feature, columns));
      readInterval(depth + 1);
      readInterval(depth + 1);
    }
  }

  void readMeans() {
    branching = integer();
    skip(2 * sizeof(int) + sizeof(float));  // the iterations, the memory in use and cb_index
    const int trees = integer();
    require(within(branching, 2, mostBranches) && within(trees, 1, mostTrees));
    for (int i = 0; i < trees; ++i) {
      readOrder();
      readMean(0);
    }
  }
  void readMean(int depth) {
    struct {
      void *center;
      float radius, mean, variance;
      int size;
      void *children, *points;
      int level;
    } node;
    require(depth < deepest);
    read(node);
    skip(centerSize);
    readChildren(node.children, node.size, sizeof(node), [&] { readMean(depth + 1); });
  }
  /// The children of a cluster, or the place of its points in the list of rows.
  template <class Next> void readChildren(const void *children, int size, size_t nodeSize, const Next &next) {
    if (children) {
      require(size_t(branching) * nodeSize <= size_t(left));
      for (int i = 0; i < branching; ++i) next();
    } else {
      const int offset = integer();
      require(size >= 0 && offset >= 0 && size <= rows && offset <= rows - size);
    }
  }

  void readClusters() {
    branching = integer();
    const int trees = integer();
    skip(3 * sizeof(int));  // the choice of centers, the leaf size and the memory in use
    require(within(branching, 2, mostBranches) && within(trees, 1, mostTrees));
    for (int i = 0; i < trees; ++i) {
      readOrder();
      readCluster(0);
    }
  }
  void readCluster(int depth) {
    struct {
      int center, size;
      void *children, *points;
      int level;
    } node;
    require(depth < deepest);
    read(node);
    require(depth == 0 || below(node.center, rows));  // the root has no center
    readChildren(node.children, node.size, sizeof(node), [&] { readCluster(depth + 1); });
  }
};

// MARK: Calls

/// What cv::flann::Index keeps in protected members.
struct SearchIndex : cv::flann::Index {
  static const cv::Mat &features(const cv::flann::Index &object) {
    requireSearch(object.*&SearchIndex::index, "The search index is empty. Build or load it first");
    return object.*&SearchIndex::features_clone;
  }
};

/// False if the file doesn't exist or belongs to other vectors, like cv::flann::Index::load.
inline bool loadIndex(cv::flann::Index &index, const cv::Mat &features, const std::string &path) {
  requireFeatures(features);
  const SavedIndex saved(path, features);
  index.release();
  if (!saved.matches) return false;
  if (saved.algorithm != cvflann::FLANN_INDEX_LSH) return index.load(features, path);
  // OpenCV keeps the probe masks of the default key size when it loads the tables, so a search leaves them.
  // The file has no tables either: OpenCV hashes the vectors again. Building does the same with the right masks.
  index.build(features, cv::flann::LshIndexParams(saved.lsh[0], saved.lsh[1], saved.lsh[2]), cvflann::FLANN_DIST_HAMMING);
  return true;
}

inline void buildIndex(cv::flann::Index &index, const cv::Mat &features, const cv::flann::IndexParams &params,
                       cvflann::flann_distance_t distance) {
  requireFeatures(features);
  if (searchParameter(params, "algorithm", cvflann::FLANN_INDEX_LINEAR) == cvflann::FLANN_INDEX_SAVED) {
    // OpenCV ignores the result here, and the next search dereferences the missing index.
    requireSearch(loadIndex(index, features, params.getString("filename")),
                  "Could not load the saved FLANN index. Check the file and the training matrix size and type.");
  } else {
    requireIndexParameters(features, params);
    index.build(features, params, distance);
  }
}
inline cv::Ptr<cv::flann::Index> newIndex() { return cv::makePtr<cv::flann::Index>(); }
inline cv::Ptr<cv::flann::Index> newIndex(const cv::Mat &features, const cv::flann::IndexParams &params,
                                          cvflann::flann_distance_t distance) {
  auto index = newIndex();
  buildIndex(*index, features, params, distance);
  return index;
}

inline void searchNearest(cv::flann::Index &index, const cv::Mat &query, const cv::_OutputArray &indices,
                          const cv::_OutputArray &distances, int count, const cv::flann::SearchParams &params) {
  const cv::Mat &features = SearchIndex::features(index);
  requireQuery(query, features);
  requireSearchParameters(params);
  requireSearch(within(count, 1, features.rows), "The number of neighbors needs to be from 1 to the number of vectors");
  index.knnSearch(query, indices, distances, count, params);
}

inline int searchRadius(cv::flann::Index &index, const cv::Mat &query, const cv::_OutputArray &indices,
                        const cv::_OutputArray &distances, double radius, int most, const cv::flann::SearchParams &params) {
  const cv::Mat &features = SearchIndex::features(index);
  requireSearch(query.rows == 1, "A radius search takes one query");
  requireQuery(query, features);
  requireSearchParameters(params);
  requireSearch(!std::isnan(radius), "The radius is not a number");
  requireSearch(most > 0, "maxResults needs a value of at least 1");
  return index.radiusSearch(query, indices, distances, radius, std::min(most, features.rows), params);
}

inline void saveIndex(const cv::flann::Index &index, const std::string &path) {
  SearchIndex::features(index);
  index.save(path);
}

} // namespace lcv
