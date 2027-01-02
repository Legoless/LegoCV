#ifndef LCV_PHOTO_CHECKS_HPP
#define LCV_PHOTO_CHECKS_HPP

#include "lcv_runtime.hpp"

namespace lcv {

/// OpenCV 5.1.0's normalized convolution needs a sample beyond the first window on
/// each line. Every step contributes at least one, so only short lines need inspection.
inline bool windowsFit(const cv::Mat &source, float sigmaS, float sigmaR) {
  if (!(sigmaR > 0) || !(sigmaS >= 0)) return false;
  // Largest of the three radii in photo/src/npr.hpp, rounded at the same steps.
  const float radius = float(std::sqrt(3.0)) * float(sigmaS * std::sqrt(3.0) * 4 / std::sqrt(63.0));
  auto shortLine = [&](int length) { return length >= 2 && length - 1 <= radius; };
  if (!shortLine(source.cols) && !shortLine(source.rows)) return true;
  cv::Mat image;
  source.convertTo(image, CV_32F, 1.0 / 255.0);
  const float scale = sigmaS / sigmaR;
  auto fits = [&](const cv::Mat &rows) {
    for (int y = 0; y < rows.rows; ++y) {
      const auto *pixels = rows.ptr<cv::Vec3f>(y);
      float length = 1;
      for (int x = 1; x < rows.cols && length <= 1 + radius; ++x) {
        const auto diff = pixels[x] - pixels[x - 1];
        length += 1 + (std::abs(diff[0]) + std::abs(diff[1]) + std::abs(diff[2])) * scale;
      }
      if (!(length > 1 + radius)) return false;
    }
    return true;
  };
  return (!shortLine(image.cols) || fits(image)) && (!shortLine(image.rows) || fits(image.t()));
}

}  // namespace lcv
#endif
