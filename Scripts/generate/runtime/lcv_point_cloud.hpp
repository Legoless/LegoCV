// Preconditions for the point cloud module.
#ifndef LCV_POINT_CLOUD_HPP
#define LCV_POINT_CLOUD_HPP

#include "lcv_runtime.hpp"
#include <opencv2/ptcloud.hpp>

namespace lcv {

/// OpenCV converts the coordinates to Float before indexing the depth image.
/// A Mat iterator follows the row stride, including for a view into a wider matrix.
inline bool sparseCoordinatesFit(const cv::Mat &points, const cv::Mat &depth) {
  if (points.empty() || points.dims != 2 || points.channels() != 2) return false;
  const cv::Mat_<cv::Vec2f> pixels = points;
  for (const auto &pixel : pixels) {
    if (!(pixel[0] >= 0 && pixel[0] < depth.cols && pixel[1] >= 0 && pixel[1] < depth.rows)) return false;
  }
  return true;
}

/// The frame overload forwards its depth to the same integrator as the matrix overload.
inline bool frameDepthFits(const cv::OdometryFrame &frame) {
  cv::Mat depth;
  frame.getDepth(depth);
  return !depth.empty() && depth.channels() == 1;
}

/// OpenCV 5.1.0 removes all copies of a point in one call. Use a wider search radius to
/// accommodate rounding of voxel bounds, then apply deletePoint's per-coordinate tolerance.
inline size_t equalCount(const cv::Octree &tree, const cv::Point3f &point) {
  if (tree.empty()) return 0;
  std::vector<cv::Point3f> near;
  const float reach = std::max({1.f, std::abs(point.x), std::abs(point.y), std::abs(point.z)}) * 1e-3f;
  tree.radiusNNSearch(point, reach, near, cv::noArray());
  return size_t(std::count_if(near.begin(), near.end(), [&](const cv::Point3f &other) {
    return std::abs(point.x - other.x) < 1e-9f && std::abs(point.y - other.y) < 1e-9f &&
           std::abs(point.z - other.z) < 1e-9f;
  }));
}

}  // namespace lcv
#endif
