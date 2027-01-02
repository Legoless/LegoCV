#ifndef LCV_STEREO_CHECKS_HPP
#define LCV_STEREO_CHECKS_HPP

#include "lcv_runtime.hpp"
#include <opencv2/stereo.hpp>

namespace lcv {

/// OpenCV reads the first rows, half a filter or block away, without checking that the image has them.
inline bool matcherFits(const cv::StereoMatcher &matcher, const cv::Mat &image) {
  if (const auto *block = dynamic_cast<const cv::StereoBM *>(&matcher))
    return block->getPreFilterType() != cv::StereoBM::PREFILTER_NORMALIZED_RESPONSE ||
           block->getPreFilterSize() / 2 <= image.rows;
  const auto *matching = dynamic_cast<const cv::StereoSGBM *>(&matcher);
  if (!matching) return true;
  // Two channels are read as three, and a fourth one is ignored along with parts of the others.
  if (image.channels() != 1 && image.channels() != 3) return false;
  const int64_t first = matching->getMinDisparity(), count = matching->getNumDisparities();
  if (count <= 0 || matching->getBlockSize() < 0) return false;
  // The columns where each disparity stays inside the image, and how far a block reaches from its center.
  const int64_t width = image.cols + std::min<int64_t>(first, 0) - std::max<int64_t>(first + count, 0);
  const bool threeWay = matching->getMode() == cv::StereoSGBM::MODE_SGBM_3WAY;
  const int64_t reach = matching->getBlockSize() > 0 ? matching->getBlockSize() / 2 : threeWay ? 1 : 2;
  return width > reach || (!threeWay && width <= 0);
}

}  // namespace lcv
#endif
