#include "CameraFixtures.hpp"

#include <opencv2/ptcloud.hpp>

namespace generated {

static void octrees(const CameraFixtures &out, const cv::Mat &points, const cv::Mat &colors) {
  auto colored = cv::Octree::createWithResolution(0.25, points, colors);
  auto plain = cv::Octree::createWithResolution(0.25, points);
  cv::Mat recovered, rgb, neighbors, distances;
  colored->getPointCloudByOctree(recovered, rgb);
  out.write("voxelPoints", recovered);
  out.write("voxelColors", rgb);

  const cv::Point3f query(0.8f, 0.6f, 0.2f);
  plain->KNNSearch(query, 4, neighbors, distances);
  out.write("nearest", neighbors);
  out.write("nearestSquared", distances);
  colored->KNNSearch(query, 3, neighbors, rgb, distances);
  // The colored KNN overload is excluded in 5.1.0. Revisit the exclusion once
  // native KNN returns the nonzero colors stored in this tree.
  CV_Assert(rgb.total() == 3 && cv::norm(rgb, cv::NORM_INF) == 0);
  const int count = plain->radiusNNSearch(query, 1.15f, neighbors, distances);
  out.write("radius", neighbors);
  out.write("radiusSquared", distances);
  const int withColors = colored->radiusNNSearch(query, 1.5f, neighbors, rgb, distances);
  out.write("radiusColored", neighbors);
  out.write("radiusColors", rgb);
  out.write("radiusColoredSquared", distances);

  const cv::Point3f point(2.5f, 1.25f, 0.5f);
  const bool inside = colored->isPointInBound(point);
  const bool outside = colored->isPointInBound({8, 1, 0});
  const bool inserted = colored->insertPoint(point, {0.25f, 0.5f, 0.75f});
  const bool removed = colored->deletePoint(point);
  const bool again = colored->deletePoint(point);
  colored->clear();
  out.values("octree", {double(plain->empty()), double(count), double(withColors), double(inside), double(outside),
                        double(inserted), double(removed), double(again), double(colored->empty())});

  // In 5.1.0 the depth-based cloud factory rejects this non-degenerate cloud
  // as out of bounds. Record the native status so Swift must preserve the error.
  int status = 0;
  try {
    cv::Octree::createWithDepth(4, points, colors);
  } catch (const cv::Exception &error) {
    status = error.code;
  }
  out.values("depthStatus", {double(status)});
}

static void sharedVoxel(const CameraFixtures &out) {
  // The first two points share a voxel. Deleting red removes only the point,
  // leaving its color at the index now occupied by green in OpenCV 5.1.
  const cv::Mat points = cv::Mat_<cv::Vec3f>({1, 3}, {{0.125f, 0, 0}, {0.5f, 0, 0}, {3.125f, 1, 0}});
  const cv::Mat colors = cv::Mat_<cv::Vec3f>({1, 3}, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}});
  auto tree = cv::Octree::createWithResolution(1, points, colors);
  cv::Mat found, rgb, squared;
  const cv::Point3f green(0.5f, 0, 0);
  const int before = tree->radiusNNSearch(green, 0.125f, found, rgb, squared);
  out.write("greenPoint", found);
  out.write("greenColor", rgb);
  out.write("greenDistance", squared);
  const bool removed = tree->deletePoint({0.125f, 0, 0});
  const int after = tree->radiusNNSearch(green, 0.125f, found, rgb, squared);
  out.write("remainingPoint", found);
  out.write("remainingColor", rgb);
  out.write("remainingDistance", squared);
  tree->getPointCloudByOctree(found, rgb);
  out.write("remainingVoxels", found);
  out.write("remainingVoxelColors", rgb);
  out.values("sharedVoxel", {double(before), double(removed), double(after)});
}

static void cloudGeometry(const CameraFixtures &out, const cv::Mat &points) {
  cv::setRNGSeed(213);
  cv::Mat kept, indices;
  cv::removeStatisticalOutliers(points, kept, 3, 1.2, indices);
  out.write("statistical", kept);
  out.write("statisticalIndices", indices);
  cv::removeRadiusOutliers(points, kept, 1.3, 2, indices);
  out.write("radiusKept", kept);
  out.write("radiusIndices", indices);
  cv::Mat low, high, center, axes, half, sphere;
  cv::boundingBox3D(points, low, high);
  cv::orientedBoundingBox3D(points, center, axes, half);
  out.write("minimum", low);
  out.write("maximum", high);
  out.write("center", center);
  out.write("axes", axes);
  out.write("extents", half);
  const double radius = cv::approxEnclosingSphere3D(points, sphere);
  out.write("sphere", sphere);
  out.values("measures", {radius, cv::estimateMedianSpacing(points)});
}

static void surface(const CameraFixtures &out) {
  const cv::Mat plane = cv::Mat_<cv::Vec3f>({7, 1}, {
      {0, 0, 0}, {1, 0, 0}, {2, 0.1f, 0}, {0.1f, 1, 0}, {1.1f, 0.8f, 0}, {2.1f, 1.2f, 0}, {0.7f, 1.9f, 0}});
  cv::Mat normals(plane.size(), CV_32FC3, cv::Scalar(0, 0, 1));
  for (int i = 1; i < plane.rows; i += 2) normals.at<cv::Vec3f>(i, 0)[2] = -1;
  cv::Mat consistent = normals.clone();
  out.write("plane", plane);
  out.write("mixedNormals", normals);
  cv::orientNormals(plane, normals, {0, 0, 5});
  cv::orientNormalsConsistent(plane, consistent, 4);
  out.write("oriented", normals);
  out.write("consistent", consistent);
  const cv::Mat radii = cv::Mat_<float>({1, 2}, {0.83f, 1.4f});
  cv::Mat vertices, triangles;
  cv::createMeshBPA(plane, normals, vertices, triangles, radii);
  CV_Assert(!triangles.empty());
  out.write("vertices", vertices);
  out.write("triangles", triangles);
}

void pointCloud(Fixtures &f) {
  const CameraFixtures out{f, "ptcloud/"};
  const cv::Mat points = cv::Mat_<float>({7, 3}, {0, 0, 0, 0.5f, 0.25f, 0.5f, 1, 0.5f, 0.25f,
                                                  0.25f, 1.25f, 0, 1.5f, 1, 0.75f, 0.5f, 1.75f, 0.25f, 3.25f, 3, 2});
  const cv::Mat colors = cv::Mat_<float>({7, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1});
  out.write("points", points);
  out.write("colors", colors);
  octrees(out, points, colors);
  sharedVoxel(out);
  cloudGeometry(out, points);
  surface(out);
}

}  // namespace generated
