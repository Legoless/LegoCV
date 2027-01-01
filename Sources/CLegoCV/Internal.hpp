// Shared by the C++ files in this target, generated ones included. Swift never sees it.
#ifndef LCV_INTERNAL_HPP
#define LCV_INTERNAL_HPP

#include "CLegoCV.h"

#include <cstdlib>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

namespace lcv {
/// See `lcv_balance`. Every handle type and every returned array counts itself.
extern thread_local int64_t balance;
}  // namespace lcv

struct lcv_mat {
  cv::Mat m;

  lcv_mat() noexcept { ++lcv::balance; }
  ~lcv_mat() { --lcv::balance; }
  lcv_mat(const lcv_mat &) = delete;
  lcv_mat &operator=(const lcv_mat &) = delete;
};

namespace lcv {

/// Stores the exception being handled for `lcv_last_error_*` and returns its status.
lcv_status recordCurrentException() noexcept;

/// Runs `body` and turns any exception into a status. Every function that can fail uses it.
template <class Body> inline lcv_status guard(Body &&body) noexcept {
  try {
    body();
    return 0;
  } catch (...) {
    return recordCurrentException();
  }
}

/// Reports an error LegoCV found itself. `function` is the name Swift users know.
[[noreturn]] void fail(cv::Error::Code code, const std::string &message, const char *function);

/// OpenCV's depth code, for example `CV_8U`.
int cvDepth(lcv_depth depth);
/// OpenCV's type code, for example `CV_8UC3`.
int cvType(lcv_depth depth, int32_t channels);
/// LegoCV's number for an OpenCV depth code.
lcv_depth depthFromCV(int depth) noexcept;

/// A new handle for a matrix OpenCV returned. Copies the pixels if nothing owns them.
lcv_mat *newHandle(cv::Mat m);

/// Copies a vector to memory that `lcv_free` releases. `convert` must not throw.
template <class C, class T, class Convert>
void copyOut(const std::vector<T> &from, C **out, size_t *count, Convert &&convert) {
  C *items = static_cast<C *>(std::malloc(sizeof(C) * (from.empty() ? 1 : from.size())));
  if (!items) throw std::bad_alloc();
  ++balance;
  for (size_t i = 0; i < from.size(); ++i) items[i] = convert(from[i]);
  *out = items;
  *count = from.size();
}

inline lcv_keypoint toC(const cv::KeyPoint &k) noexcept {
  return {k.pt.x, k.pt.y, k.size, k.angle, k.response, k.octave, k.class_id};
}

}  // namespace lcv

#endif
