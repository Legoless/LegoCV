// Input handling for the videoio module.
#ifndef LCV_VIDEOIO_CHECKS_HPP
#define LCV_VIDEOIO_CHECKS_HPP

#include "lcv_imgcodecs_checks.hpp"
#include <opencv2/videoio.hpp>

namespace lcv {

/// The Motion JPEG reader moves before the first frame for negative indices.
/// The parameter lookup uses the first occurrence of a key.
inline bool startsInside(int backend, const std::vector<int> &params) {
  if (backend != cv::CAP_ANY && backend != cv::CAP_OPENCV_MJPEG) return true;
  for (size_t i = 0; i + 1 < params.size(); i += 2)
    if (params[i] == cv::CAP_PROP_POS_FRAMES) return params[i + 1] >= 0;
  return true;
}

/// Reset the Motion JPEG iterator before a retrieve with no preceding grab.
inline void prepareRetrieve(cv::VideoCapture &capture) {
  if (capture.isOpened() && capture.get(cv::CAP_PROP_BACKEND) == cv::CAP_OPENCV_MJPEG &&
      capture.get(cv::CAP_PROP_POS_FRAMES) == 0)
    capture.set(cv::CAP_PROP_POS_FRAMES, 0);
}

/// Only image sequences need an encoder suffix. Keep no copy of the output path.
struct WriterInput {
  cv::Size size;
  int written = 0;
  std::string suffix;

  void open(const cv::VideoWriter &writer, cv::Size frameSize, const std::string &name) {
    size = frameSize;
    written = 0;
    suffix = writer.get(cv::CAP_PROP_BACKEND) == cv::CAP_IMAGES ? "." + extension(name) : "";
  }

  /// The built-in Motion JPEG writer reuses every stripe buffer allocated by earlier writes.
  /// The effective count depends on frame dimensions, color and the last written setting.
  int count(double value) const {
    if (value < 0) return int64_t(size.width) * size.height > 96 * 96 ? 4 : 1;
    return value > 0 && value <= INT_MAX ? cvCeil(value) : 0;
  }

  bool accepts(const cv::VideoWriter &writer, double value) const {
    return writer.get(cv::CAP_PROP_BACKEND) != cv::CAP_OPENCV_MJPEG || count(value) >= std::max(1, written);
  }

  void record(const cv::VideoWriter &writer, const cv::Mat &frame) {
    if (writer.get(cv::CAP_PROP_BACKEND) != cv::CAP_OPENCV_MJPEG) return;
    // A one-channel frame with triple height holds the three planes of a color image.
    const int block = frame.channels() == 1 && frame.rows == size.height ? 8 : 16;
    written = std::min(count(writer.get(cv::VIDEOWRITER_PROP_NSTRIPES)), (size.height - 1) / block + 1);
  }
};

}  // namespace lcv

#endif
