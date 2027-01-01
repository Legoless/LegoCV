#include "CLegoCVTesting.h"
#include "Generated/lcv_core.hpp"

lcv_status lcvt_partial_results(void) noexcept {
  return lcv::guard([&] {
    lcv::Results results;
    lcv::out(results, std::vector<std::vector<cv::Mat>>{{cv::Mat(2, 3, CV_8U)}, {cv::Mat(1, 1, CV_32F)}});
    lcv::out(results, std::vector<std::string>{"blue", "red"});
    // Converting the last element fails after allocating a handle and all the earlier results.
    lcv::out(results, std::vector<cv::Ptr<cv::TickMeter>>{cv::makePtr<cv::TickMeter>(), {}});
  });
}
