#include "CLegoCVTesting.h"
#include "Generated/lcv_core.hpp"
#include "Generated/lcv_videoio.hpp"

lcv_status lcvt_partial_results(void) noexcept {
  return lcv::guard([&] {
    lcv::Results results;
    lcv::out(results, std::vector<std::vector<cv::Mat>>{{cv::Mat(2, 3, CV_8U)}, {cv::Mat(1, 1, CV_32F)}});
    lcv::out(results, std::vector<std::string>{"blue", "red"});
    // Converting the last element fails after allocating a handle and all the earlier results.
    lcv::out(results, std::vector<cv::Ptr<cv::TickMeter>>{cv::makePtr<cv::TickMeter>(), {}});
  });
}

lcv_status lcvt_nested_result(void) noexcept {
  return lcv::guard([&] {
    cv::Mat kept(2, 2, CV_8U, cv::Scalar(7));
    lcv::Results results;
    const auto outer = lcv::out(results, std::vector<std::vector<cv::Mat>>{{kept}});
    results.commit();
    auto *inner = static_cast<lcv_array *>(outer.data);
    auto **items = static_cast<lcv_mat **>(inner->data);
    const bool independent = lcv_mat_is_exclusive(items[0]);
    lcv_mat_free(items[0]);
    lcv_free(items);
    lcv_free(inner);
    if (!independent) lcv::fail(cv::Error::StsError, "Nested result still aliases its owner", "");
  });
}

namespace {
struct ChannelCapture final : cv::VideoCapture {
  bool isOpened() const override { return true; }
  bool retrieve(cv::OutputArray image, int flag) override {
    cv::Mat(1, 1, CV_32S, cv::Scalar(flag)).copyTo(image);
    return true;
  }
};
}  // namespace

lcv_status lcvt_channel_capture(lcv_videoio_VideoCapture **out) noexcept {
  return lcv::guard([&] { *out = lcv::newObject<cv::VideoCapture>(cv::makePtr<ChannelCapture>()); });
}
