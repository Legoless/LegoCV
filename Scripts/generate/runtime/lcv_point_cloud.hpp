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

/// The cube that OpenCV builds around a point cloud. Depth 0 marks a cloud it can't hold.
struct OctreeCube {
  cv::Point3f origin;
  double resolution = 0;
  int depth = 0;
};

/// OpenCV 5.1.0 finds a point's cell from the lowest `depth` bits of its index. A point on the
/// far face of the cube is in bounds, but its index has one more bit, so it lands in another cell.
inline bool octreeHolds(const cv::Point3f &point, const cv::Point3f &origin, double resolution, int depth) {
  const double cells = std::ldexp(1.0, depth);
  for (const float distance : {point.x - origin.x, point.y - origin.y, point.z - origin.z}) {
    const double index = std::floor(distance / resolution);
    if (!(index >= 0 && index < cells)) return false;
  }
  return true;
}

/// Follows cv::Octree::Impl::fill. It rounds the largest extent up to a power of two with an integer
/// shift, so the cube needs a side from 1 to 2^30. The factory with a depth then halves that side.
/// Pass a resolution of 0 to derive it from the depth.
inline OctreeCube octreeCube(const cv::Mat &cloud, double resolution, int depth = 0) {
  const size_t count = cloud.total() * size_t(cloud.channels());
  if (cloud.empty() || cloud.depth() != CV_32F || count % 3) return {};
  // A 3 x N matrix with one channel has a point in each column, except for 3 x 3.
  const bool columns = cloud.channels() == 1 && cloud.dims == 2 && cloud.rows == 3 && cloud.cols != 3;
  const cv::Mat points = columns ? cv::Mat(cloud.t()) : cloud;
  CV_Assert(points.isContinuous());
  const float *value = points.ptr<float>();
  cv::Point3f low(value[0], value[1], value[2]), high = low;
  for (size_t i = 0; i < count; i += 3) {
    const cv::Point3f point(value[i], value[i + 1], value[i + 2]);
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) return {};
    low = {std::min(low.x, point.x), std::min(low.y, point.y), std::min(low.z, point.z)};
    high = {std::max(high.x, point.x), std::max(high.y, point.y), std::max(high.z, point.z)};
  }
  const double extent = std::max({high.x - low.x, high.y - low.y, high.z - low.z});
  const double power = extent > 0 ? std::ceil(std::log2(extent)) : 0;
  if (!(power >= 0 && power <= 30)) return {};
  const double side = std::ldexp(1.0, int(power));
  if (depth > 0) {
    if (depth > 29) return {};
    resolution = side / std::ldexp(1.0, depth + 1);
  } else {
    if (!(resolution > 0 && resolution < side)) return {};
    const double levels = std::ceil(std::log2(side / resolution));
    if (levels > 30) return {};
    depth = int(levels);
  }
  const cv::Point3f origin(float(std::floor(low.x / resolution) * resolution),
                           float(std::floor(low.y / resolution) * resolution),
                           float(std::floor(low.z / resolution) * resolution));
  if (!octreeHolds(low, origin, resolution, depth) || !octreeHolds(high, origin, resolution, depth)) return {};
  return {origin, resolution, depth};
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
