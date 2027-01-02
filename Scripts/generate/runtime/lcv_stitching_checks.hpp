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

/// Replacement images are indexed using the original component, even if some input images were discarded.
inline bool replacementsFit(const cv::Stitcher &object, const std::vector<cv::Mat> &images) {
  if (images.empty()) return true;
  for (int i : object.component())
    if (size_t(i) >= images.size()) return false;
  return true;
}

/// Only the scalar implementation indexes its gains without a bounds check. Avoid copying
/// the full gain maps of a block compensator just to count them.
inline bool compensates(const cv::detail::ExposureCompensator &object, int index) {
  const auto *gain = dynamic_cast<const cv::detail::GainCompensator *>(&object);
  return !gain || size_t(index) < gain->gains().size();
}

}  // namespace lcv
#endif
