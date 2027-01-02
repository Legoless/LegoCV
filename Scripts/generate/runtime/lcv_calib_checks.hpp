#ifndef LCV_CALIB_CHECKS_HPP
#define LCV_CALIB_CHECKS_HPP

#include "lcv_runtime.hpp"

namespace lcv {

/// The fisheye calibration converts each view to Double, then reads it as triples and pairs
/// without comparing their number.
inline bool viewsFit(const std::vector<cv::Mat> &objects, const std::vector<cv::Mat> &images) {
  return objects.size() == images.size() &&
         std::equal(objects.begin(), objects.end(), images.begin(), [](const cv::Mat &object, const cv::Mat &image) {
           return !object.empty() && object.channels() == 3 && image.channels() == 2 && object.total() == image.total();
         });
}

/// OpenCV takes the number of points from the first frame. It skips the image points of a frame
/// that a camera didn't see, so those may be missing.
inline bool viewsFit(const std::vector<cv::Mat> &objects, const std::vector<std::vector<cv::Mat>> &images,
                     const cv::Mat &seen) {
  if (objects.empty() || seen.dims != 2 || seen.elemSize() != 1 || seen.rows != int(images.size()) ||
      seen.cols != int(objects.size()))
    return false;
  const size_t count = objects[0].total() * size_t(objects[0].channels()) / 3;
  const auto complete = [&](const cv::Mat &points, size_t values) {
    return !points.empty() && points.total() * size_t(points.channels()) == values && cv::checkRange(points);
  };
  for (const auto &points : objects)
    if (!complete(points, count * 3)) return false;
  for (int camera = 0; camera < seen.rows; ++camera) {
    if (images[size_t(camera)].size() != objects.size()) return false;
    for (int frame = 0; frame < seen.cols; ++frame)
      if (seen.at<uchar>(camera, frame) && !complete(images[size_t(camera)][size_t(frame)], count * 2)) return false;
  }
  return true;
}

}  // namespace lcv
#endif
