#ifndef LCV_IMGCODECS_CHECKS_HPP
#define LCV_IMGCODECS_CHECKS_HPP

#include "lcv_runtime.hpp"
#include <cctype>

namespace lcv {

/// The PNG encoder uses the first frame's row length for every frame. Match OpenCV's
/// case-insensitive extension lookup, including its stop at the first non-alphanumeric.
inline bool framesFit(const std::string &name, const std::vector<cv::Mat> &frames) {
  const char *suffix = std::strrchr(name.c_str(), '.');
  if (!suffix || frames.empty()) return true;
  std::string extension;
  for (++suffix; std::isalnum(static_cast<unsigned char>(*suffix)); ++suffix)
    extension += char(std::tolower(static_cast<unsigned char>(*suffix)));
  if (extension != "png" && extension != "apng") return true;
  return std::all_of(frames.begin(), frames.end(), [&](const cv::Mat &frame) {
    return frame.dims == 2 && frame.size() == frames.front().size() && frame.type() == frames.front().type();
  });
}

}  // namespace lcv
#endif
