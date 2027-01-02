#ifndef LCV_STITCHING_CHECKS_HPP
#define LCV_STITCHING_CHECKS_HPP

#include "lcv_runtime.hpp"
#include <opencv2/stitching.hpp>
#include <opencv2/stitching/detail/exposure_compensate.hpp>

namespace lcv {

/// Stitching indexes corresponding masks without checking the length or pixel layout.
template <class Image> bool validMasks(const std::vector<Image> &images, const std::vector<Image> &masks) {
  if (images.size() != masks.size()) return false;
  for (size_t i = 0; i < images.size(); ++i)
    if (images[i].empty() || masks[i].type() != CV_8U || masks[i].size() != images[i].size()) return false;
  return true;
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

/// Only the scalar implementation indexes its gains without a bounds check. Avoid copying
/// the full gain maps of a block compensator just to count them.
inline bool compensates(const cv::detail::ExposureCompensator &object, int index) {
  const auto *gain = dynamic_cast<const cv::detail::GainCompensator *>(&object);
  return !gain || size_t(index) < gain->gains().size();
}

}  // namespace lcv
#endif
