#include "lcv_runtime.hpp"

lcv_status lcv_fail_dimensions(size_t count) noexcept {
  return lcv::guard([&] {
    lcv::fail(cv::Error::StsOutOfRange, std::to_string(count) + " dimensions exceed MatShape's limit", "MatShape");
  });
}

lcv_status lcv_fail_size(int64_t value) noexcept {
  return lcv::guard([&] {
    lcv::fail(cv::Error::StsOutOfRange, std::to_string(value) + " is negative for size_t", "");
  });
}
