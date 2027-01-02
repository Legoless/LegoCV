#ifndef LCV_PHOTO_CHECKS_HPP
#define LCV_PHOTO_CHECKS_HPP

#include "lcv_runtime.hpp"

namespace lcv {

/// The exposure functions read the times as Float and take the planes of every image without checking.
inline bool validExposures(const std::vector<cv::Mat> &images, const cv::Mat &times) {
  return times.type() == CV_32F && times.dims <= 2 && times.total() == images.size() && !images.empty() &&
         std::none_of(images.begin(), images.end(), [](const cv::Mat &image) { return image.empty(); });
}

/// The calibrations step through the pixels of an image as if its rows had no padding.
inline void removePadding(std::vector<cv::Mat> &images) {
  for (auto &image : images)
    if (!image.isContinuous()) image = image.clone();
}

/// cv::AlignMTB halves images of bytes until the larger side is 1 and needs at least one level.
inline bool validAlignment(const cv::Mat &image, int maxBits) {
  return image.depth() == CV_8U && std::max(image.rows, image.cols) > 1 && maxBits > 0;
}

/// Non-local means keeps the distance of two template windows in an int and looks up its weight with it.
/// The colored overloads process a luminance plane and a two-channel chroma plane separately.
inline bool validWindows(const cv::Mat &image, int templateSize, int searchSize, int norm = cv::NORM_L2,
                         bool colored = false) {
  if (templateSize < 0 || searchSize < 0) return false;
  const double side = templateSize / 2 * 2 + 1, top = image.depth() == CV_16U ? 65535 : 255;
  return side * side * (colored ? 2 : image.channels()) * (norm == cv::NORM_L2 ? top * top : top) <= INT_MAX;
}

/// The normalized convolution adds up the differences along each row and column and looks for the first
/// pixel that is farther than its radius from the start. If there is none it reads outside of its sums.
/// This follows cv::Domain_Filter in photo/src/npr.hpp, including the rounding to Float.
inline bool fitsConvolution(const cv::Mat &image, float spatial, float range) {
  const float sigma = float(spatial * std::sqrt(3.0) * 4 / std::sqrt(63.0)), scale = spatial / range;
  const float end = 1 + float(std::sqrt(3.0)) * sigma;
  // The filter skips singletons. Every step on a longer line contributes at least one.
  const auto needsCheck = [&](int length) { return length > 1 && length <= end; };
  if (!needsCheck(image.cols) && !needsCheck(image.rows)) return true;
  cv::Mat pixels;
  image.convertTo(pixels, CV_32F, 1.0 / 255.0);
  const int channels = pixels.channels();
  const auto reaches = [&](const float *values, int count, size_t step) {
    float position = 1;
    for (int i = 1; i < count && !(position > end); ++i, values += step) {
      float difference = 0;
      for (int c = 0; c < channels; ++c) difference += std::abs(values[step + c] - values[c]);
      position += 1 + difference * scale;
    }
    return position > end;
  };
  if (needsCheck(pixels.cols)) {
    for (int y = 0; y < pixels.rows; ++y)
      if (!reaches(pixels.ptr<float>(y), pixels.cols, channels)) return false;
  }
  if (needsCheck(pixels.rows)) {
    for (int x = 0; x < pixels.cols; ++x)
      if (!reaches(pixels.ptr<float>() + x * channels, pixels.rows, pixels.step1())) return false;
  }
  return true;
}

/// A stored color model evaluates its polynomials with one Double more than the degree in the file.
inline bool validCurve(const cv::FileNode &linear, std::initializer_list<const char *> names, bool logarithmic) {
  for (const char *name : names) {
    const cv::FileNode node = logarithmic ? linear[name]["p"] : linear[name];
    if (!node.isMap() || !node["deg"].isInt() || !node["p"].isMap()) return false;
    const int degree = node["deg"];
    cv::Mat values;
    node["p"] >> values;
    if (degree < 0 || values.type() != CV_64F || values.dims != 2 || values.cols != 1 ||
        values.rows - 1 != degree) return false;
  }
  return true;
}

inline cv::Rect imageBounds(std::initializer_list<const lcv_mat *> sources) {
  for (auto *input : sources)
    if (input && !input->m.empty()) return cv::Rect(cv::Point(), input->m.size());
  return {};
}

}  // namespace lcv
#endif
