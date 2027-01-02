#ifndef LCV_GEOMETRY_CHECKS_HPP
#define LCV_GEOMETRY_CHECKS_HPP

#include "lcv_runtime.hpp"
#include <opencv2/geometry.hpp>

namespace lcv {

/// OpenCV returns the hull directly when it already fits. Otherwise its polygon solver
/// cannot form a chain for triangles or for some large polygons one vertex short of the hull.
inline bool polygonFits(const cv::Mat &points, int k) {
  if (k > 3 && k < 8) return true;
  std::vector<cv::Point2f> hull;
  cv::convexHull(points, hull);
  return hull.size() <= size_t(k) || (k > 3 && hull.size() != size_t(k) + 1);
}

/// Parallel PROSAC can exhaust the sampler's random number table in OpenCV 5.1.0.
inline bool samplerFits(const cv::UsacParams &params) {
  return !params.isParallel || params.sampler != cv::SAMPLING_PROSAC;
}

/// With distortion, USAC tries to build the neighborhood graph from an empty matrix.
inline bool needsNeighbors(const cv::UsacParams &params) {
  return params.sampler == cv::SAMPLING_NAPSAC || params.sampler == cv::SAMPLING_PROGRESSIVE_NAPSAC ||
         params.loMethod == cv::LOCAL_OPTIM_GC;
}

}  // namespace lcv
#endif
