#ifndef LCV_FEATURE_CHECKS_HPP
#define LCV_FEATURE_CHECKS_HPP

#include "lcv_flann_checks.hpp"
#include <opencv2/features.hpp>

namespace lcv {

/// SIFT bins angles in [0, 360). Detectors without an orientation use -1 for that field.
/// Only change the converted list, and only for the SIFT implementation.
inline void normalizeSiftAngles(const cv::Algorithm &object, std::vector<cv::KeyPoint> &points) {
  if (!dynamic_cast<const cv::SIFT *>(&object)) return;
  for (auto &point : points) {
    CV_Assert(std::isfinite(point.angle));
    point.angle = std::fmod(point.angle, 360.f);
    if (point.angle < 0) point.angle += 360.f;
    if (point.angle == 360.f) point.angle = 0;  // rounding after adding a tiny negative angle
  }
}

/// Annoy stores no file header. Validate the node layout for the requested vector length and
/// metric before OpenCV replaces the current index. Metrics with identical layouts cannot be
/// distinguished. Offsets follow modules/features/3rdparty/annoy/annoylib.h in OpenCV 5.1.0.
inline bool annoyFits(const std::string &path, int dimension, int metric) {
  if (dimension <= 0) return false;
  const bool hamming = metric == cv::ANNIndex::DIST_HAMMING;
  const bool minkowski = metric == cv::ANNIndex::DIST_EUCLIDEAN || metric == cv::ANNIndex::DIST_MANHATTAN;
  const size_t header = metric == cv::ANNIndex::DIST_DOTPRODUCT ? 24 : minkowski ? 16 : 12;
  const size_t stride = header + size_t(dimension) * (hamming ? 1 : sizeof(float));
  const size_t firstChild = minkowski ? 2 : 1;
  const size_t capacity = stride / sizeof(int32_t) - firstChild;
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const std::streamoff bytes = file.tellg();
  if (bytes <= 0 || bytes % std::streamoff(stride)) return false;
  const auto count = bytes / std::streamoff(stride);
  if (count > INT32_MAX) return false;

  // The last root records the number of items. An item can be absent or a single leaf.
  int32_t items = 0;
  file.seekg(-std::streamoff(stride), std::ios::end);
  if (!file.read(reinterpret_cast<char *>(&items), sizeof items) || items < 1 || items > count) return false;
  file.seekg(0);
  std::vector<int32_t> node((stride + sizeof(int32_t) - 1) / sizeof(int32_t));
  for (int32_t i = 0; i < count; ++i) {
    if (!file.read(reinterpret_cast<char *>(node.data()), std::streamsize(stride))) return false;
    const int32_t below = node[0];
    if (i < items) {
      if (below != 0 && below != 1) return false;
      continue;
    }
    if (below < 1 || below > items) return false;
    // Small subtrees store a list of item numbers. Larger ones have two child nodes.
    const bool list = size_t(below) <= capacity;
    const size_t length = list ? size_t(below) : 2;
    for (size_t j = 0; j < length; ++j) {
      const int32_t child = node[firstChild + j];
      if (child < 0 || child >= (list ? items : count)) return false;
    }
    if (hamming && !list && reinterpret_cast<const uint8_t *>(node.data())[header] / 8 >= dimension)
      return false;  // split bit outside this vector
  }
  return true;
}

/// FlannBasedMatcher can finish training with an unbuilt index when loading a saved file failed.
/// The two-input overloads train a temporary matcher, so check an equivalent copy in that case.
struct FlannMatcher : cv::FlannBasedMatcher {
  static bool ready(cv::DescriptorMatcher &object, const cv::Mat *train = nullptr) {
    auto *matcher = dynamic_cast<cv::FlannBasedMatcher *>(&object);
    if (!matcher) return true;
    const auto &parameters = matcher->*&FlannMatcher::indexParams;
    if (!parameters) return true;
    std::vector<cv::String> names, texts;
    std::vector<cv::flann::FlannIndexType> types;
    std::vector<double> numbers;
    parameters->getAll(names, types, texts, numbers);
    bool saved = false;
    for (size_t i = 0; i < names.size(); ++i)
      if (names[i] == "algorithm") saved = numbers[i] == cvflann::FLANN_INDEX_SAVED;
    if (!saved) return true;
    if (!searchable(parameters->getString("filename"))) return false;
    cv::Ptr<cv::DescriptorMatcher> copy;
    if (train) {
      if (train->empty()) return true;
      copy = object.clone(true);
      copy->add(std::vector<cv::Mat>{*train});
      matcher = dynamic_cast<cv::FlannBasedMatcher *>(copy.get());
      if (!matcher) return false;
    }
    if (matcher->empty()) return true;
    matcher->train();
    const auto &index = matcher->*&FlannMatcher::flannIndex;
    return index && SearchIndex<cv::flann::Index>::built(*index);
  }
};

/// Cross-checked BFMatcher radius searches index the mask without validating its dimensions.
inline bool masksFit(const std::vector<cv::Mat> &masks, const cv::Mat &query, const std::vector<cv::Mat> &train) {
  if (masks.empty()) return true;
  if (masks.size() != train.size()) return false;
  for (size_t i = 0; i < masks.size(); ++i)
    if (!masks[i].empty() && (masks[i].type() != CV_8UC1 || masks[i].rows != query.rows || masks[i].cols != train[i].rows))
      return false;
  return true;
}

}  // namespace lcv
#endif
