#include "Internal.hpp"

#include <opencv2/features.hpp>
#include <opencv2/imgproc.hpp>

namespace {

int cvCode(lcv_color_conversion conversion) {
  switch (conversion) {
    case LCV_COLOR_BGR_TO_GRAY: return cv::COLOR_BGR2GRAY;
    case LCV_COLOR_GRAY_TO_BGR: return cv::COLOR_GRAY2BGR;
    case LCV_COLOR_BGR_TO_RGB: return cv::COLOR_BGR2RGB;
  }
  lcv::fail(cv::Error::StsBadFlag, "Unknown colour conversion", "cvtColor");
}

int cvFlag(lcv_interpolation interpolation) {
  switch (interpolation) {
    case LCV_INTERPOLATION_NEAREST: return cv::INTER_NEAREST;
    case LCV_INTERPOLATION_LINEAR: return cv::INTER_LINEAR;
    case LCV_INTERPOLATION_CUBIC: return cv::INTER_CUBIC;
    case LCV_INTERPOLATION_AREA: return cv::INTER_AREA;
  }
  lcv::fail(cv::Error::StsBadFlag, "Unknown interpolation", "resize");
}

}  // namespace

lcv_status lcv_cvt_color(const lcv_mat *src, lcv_mat *dst, lcv_color_conversion conversion) noexcept {
  return lcv::guard([&] { cv::cvtColor(src->m, dst->m, cvCode(conversion)); });
}

lcv_status lcv_resize(const lcv_mat *src, lcv_mat *dst, int32_t width, int32_t height,
                      lcv_interpolation interpolation) noexcept {
  return lcv::guard([&] { cv::resize(src->m, dst->m, cv::Size(width, height), 0, 0, cvFlag(interpolation)); });
}

lcv_status lcv_gaussian_blur(const lcv_mat *src, lcv_mat *dst, int32_t kernel_width, int32_t kernel_height,
                             double sigma_x, double sigma_y) noexcept {
  return lcv::guard([&] { cv::GaussianBlur(src->m, dst->m, cv::Size(kernel_width, kernel_height), sigma_x, sigma_y); });
}

lcv_status lcv_canny(const lcv_mat *src, lcv_mat *dst, double low, double high, int32_t aperture,
                     bool l2_gradient) noexcept {
  return lcv::guard([&] { cv::Canny(src->m, dst->m, low, high, aperture, l2_gradient); });
}

lcv_status lcv_orb(const lcv_mat *image, int32_t max_features, lcv_keypoint **keypoints, size_t *count,
                   lcv_mat *descriptors) noexcept {
  return lcv::guard([&] {
    std::vector<cv::KeyPoint> found;
    cv::ORB::create(max_features)->detectAndCompute(image->m, cv::noArray(), found, descriptors->m);
    lcv::copyOut(found, keypoints, count, lcv::toC);
  });
}
