#ifndef LCV_VIDEO_CHECKS_HPP
#define LCV_VIDEO_CHECKS_HPP

#include "lcv_runtime.hpp"
#include <opencv2/video/background_segm.hpp>
#include <opencv2/video/tracking.hpp>

namespace lcv {

/// OpenCV allocates this many samples or mixtures per pixel when it initializes the model.
/// The setters change the count without resizing that allocation.
inline int modelSize(const cv::Algorithm &object) {
  if (auto *knn = dynamic_cast<const cv::BackgroundSubtractorKNN *>(&object)) return knn->getNSamples();
  if (auto *mog = dynamic_cast<const cv::BackgroundSubtractorMOG2 *>(&object)) return mog->getNMixtures();
  return 0;
}

/// OpenCV computes the length of the whole model as an int. KNN keeps three lists of samples with a
/// flag each, and MOG2 a weight and a variance for each mixture. A settings file can hold any count.
inline bool modelFits(const cv::Algorithm &object, const cv::Mat &image) {
  const bool knn = dynamic_cast<const cv::BackgroundSubtractorKNN *>(&object);
  const double values = knn ? 3 * (image.channels() + 1) : image.channels() + 2;
  return modelSize(object) > 0 && values * modelSize(object) * image.rows * image.cols <= std::numeric_limits<int>::max();
}

/// MIL samples inside the image. Its Haar feature generator needs room for at least one pair
/// of adjacent rectangles of area five or more. Otherwise it keeps trying forever.
inline bool trackable(const cv::Tracker &tracker, const cv::Mat &image, const cv::Rect &box) {
  if (!dynamic_cast<const cv::TrackerMIL *>(&tracker)) return true;
  if (box.empty() || box.x < 0 || box.y < 0 || box.width > image.cols - box.x || box.height > image.rows - box.y)
    fail(cv::Error::StsBadArg, "Clip the tracking box to the image first, for example with CGRect.intersection(_:).",
         "TrackerMIL.init");
  const int64_t w = box.width - 1, h = box.height - 1;
  return std::max(w / 2 * h, h / 2 * w) >= 5;
}

}  // namespace lcv
#endif
