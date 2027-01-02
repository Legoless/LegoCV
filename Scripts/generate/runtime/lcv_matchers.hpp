// Matches descriptors. cv::FlannBasedMatcher builds its index during the first search, and OpenCV doesn't check it.
#pragma once

#include "lcv_search.hpp"
#include <opencv2/features.hpp>

namespace lcv {

/// What cv::FlannBasedMatcher keeps in protected members.
struct FlannMatcher : cv::FlannBasedMatcher {
  /// Builds the index as cv::FlannBasedMatcher::train does, with the checks for cv::flann::Index. It fails
  /// if the parameters name a saved index that doesn't exist or belongs to other descriptors.
  static void prepare(cv::FlannBasedMatcher &matcher) {
    auto &index = matcher.*&FlannMatcher::flannIndex;
    auto &merged = matcher.*&FlannMatcher::mergedDescriptors;
    if (index && merged.size() >= matcher.*&FlannMatcher::addedDescCount) return;
    merged.set(matcher.getTrainDescriptors());
    index.reset();
    index = newIndex(merged.getDescriptors(), *(matcher.*&FlannMatcher::indexParams), cvflann::FLANN_DIST_L2);
  }
  static const cv::Mat &features(const cv::FlannBasedMatcher &matcher) {
    return (matcher.*&FlannMatcher::mergedDescriptors).getDescriptors();
  }
  static const cv::flann::IndexParams &searching(const cv::FlannBasedMatcher &matcher) {
    return *(matcher.*&FlannMatcher::searchParams);
  }
};

inline void trainMatcher(cv::DescriptorMatcher &matcher) {
  auto *flann = dynamic_cast<cv::FlannBasedMatcher *>(&matcher);
  if (!flann) return matcher.train();
  requireSearch(!matcher.empty(), "The matcher has no training descriptors");
  FlannMatcher::prepare(*flann);
}

/// Prepares a search for `count` neighbors. Like OpenCV, a search without descriptors finds nothing.
inline void prepareMatcher(cv::DescriptorMatcher &matcher, const cv::Mat &query, int count) {
  auto *flann = dynamic_cast<cv::FlannBasedMatcher *>(&matcher);
  if (!flann || matcher.empty() || query.empty()) return;
  FlannMatcher::prepare(*flann);
  const cv::Mat &features = FlannMatcher::features(*flann);
  requireQuery(query, features);
  requireSearchParameters(FlannMatcher::searching(*flann));
  requireSearch(count <= features.rows, "There are fewer training descriptors than requested matches");
}

/// OpenCV also compares one set of descriptors with another in a copy of the matcher.
inline cv::Ptr<cv::DescriptorMatcher> trainedCopy(const cv::DescriptorMatcher &matcher, const cv::Mat &train) {
  auto copy = matcher.clone(true);
  copy->add(train);
  return copy;
}

using Matches = std::vector<cv::DMatch>;
using MatchLists = std::vector<std::vector<cv::DMatch>>;
using Masks = std::vector<cv::Mat>;

inline void matchDescriptors(cv::DescriptorMatcher &matcher, const cv::Mat &query, Matches &matches, const Masks &masks) {
  prepareMatcher(matcher, query, 1);
  matcher.match(query, matches, masks);
}
inline void matchDescriptors(cv::DescriptorMatcher &matcher, const cv::Mat &query, const cv::Mat &train, Matches &matches,
                             const cv::Mat &mask) {
  matchDescriptors(*trainedCopy(matcher, train), query, matches, {mask});
}

inline void matchNearest(cv::DescriptorMatcher &matcher, const cv::Mat &query, MatchLists &matches, int count,
                         const Masks &masks, bool compact) {
  prepareMatcher(matcher, query, count);
  matcher.knnMatch(query, matches, count, masks, compact);
}
inline void matchNearest(cv::DescriptorMatcher &matcher, const cv::Mat &query, const cv::Mat &train, MatchLists &matches,
                         int count, const cv::Mat &mask, bool compact) {
  matchNearest(*trainedCopy(matcher, train), query, matches, count, {mask}, compact);
}

inline void matchRadius(cv::DescriptorMatcher &matcher, const cv::Mat &query, MatchLists &matches, float distance,
                        const Masks &masks, bool compact) {
  prepareMatcher(matcher, query, 1);
  matcher.radiusMatch(query, matches, distance, masks, compact);
}
inline void matchRadius(cv::DescriptorMatcher &matcher, const cv::Mat &query, const cv::Mat &train, MatchLists &matches,
                        float distance, const cv::Mat &mask, bool compact) {
  matchRadius(*trainedCopy(matcher, train), query, matches, distance, {mask}, compact);
}

} // namespace lcv
