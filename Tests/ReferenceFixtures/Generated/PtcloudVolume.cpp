#include "CameraFixtures.hpp"

#include <opencv2/ptcloud/volume.hpp>

#include <algorithm>
#include <numeric>
#include <tuple>

namespace generated {

static cv::VolumeSettings volumeSettings(const CameraFixtures &out) {
  cv::VolumeSettings settings;
  settings.setIntegrateWidth(32);
  settings.setIntegrateHeight(24);
  settings.setRaycastWidth(14);
  settings.setRaycastHeight(10);
  settings.setDepthFactor(1);
  settings.setVoxelSize(0.0625f);
  settings.setTsdfTruncateDistance(0.1875f);
  settings.setGradientDeltaFactor(0.75f);
  settings.setVolumeUnitHideThreshold(5);
  settings.setMaxDepth(3);
  settings.setMaxWeight(19);
  settings.setRaycastStepFactor(0.5f);
  const cv::Mat origin = cv::Mat_<float>({4, 4}, {1, 0, 0, -0.5f, 0, 1, 0, -0.375f, 0, 0, 1, 0.5f, 0, 0, 0, 1});
  const cv::Mat resolution = cv::Mat_<int>({3, 1}, {16, 12, 16});
  const cv::Mat integrate = cv::Mat_<float>({3, 3}, {32, 0, 15.5f, 0, 31, 11.5f, 0, 0, 1});
  const cv::Mat raycast = cv::Mat_<float>({3, 3}, {22, 0, 6.5f, 0, 21, 4.5f, 0, 0, 1});
  settings.setVolumePose(origin);
  settings.setVolumeResolution(resolution);
  settings.setCameraIntegrateIntrinsics(integrate);
  settings.setCameraRaycastIntrinsics(raycast);
  cv::Mat value;
  settings.getVolumePose(value);
  out.write("volumeOrigin", value);
  settings.getVolumeResolution(value);
  out.write("volumeResolution", value);
  settings.getVolumeStrides(value);
  out.write("volumeStrides", value);
  settings.getCameraIntegrateIntrinsics(value);
  out.write("integrateK", value);
  settings.getCameraRaycastIntrinsics(value);
  out.write("raycastK", value);
  out.values("volumeSettings", {double(settings.getIntegrateWidth()), double(settings.getIntegrateHeight()),
                                double(settings.getRaycastWidth()), double(settings.getRaycastHeight()),
                                settings.getDepthFactor(), settings.getVoxelSize(), settings.getTsdfTruncateDistance(),
                                settings.getGradientDeltaFactor(), double(settings.getVolumeUnitHideThreshold()),
                                settings.getMaxDepth(), double(settings.getMaxWeight()), settings.getRaycastStepFactor(),
                                double(cv::VolumeType::ColorTSDF), double(cv::Volume::VOLUME_UNIT)});
  return settings;
}

// Parallel extraction returns chunks in completion order. This plane has one
// crossing per (x,y). Move all three attributes together into coordinate order.
static void orderedSurface(const CameraFixtures &out, const std::string &name,
                           const cv::Mat &points, const cv::Mat &normals, const cv::Mat &colors = {}) {
  CV_Assert(!points.empty() && points.rows == normals.rows && (colors.empty() || colors.rows == points.rows));
  std::vector<int> order(points.rows);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    const auto &p = points.at<cv::Vec4f>(a, 0), &q = points.at<cv::Vec4f>(b, 0);
    return std::tie(p[0], p[1], p[2]) < std::tie(q[0], q[1], q[2]);
  });
  auto write = [&](const std::string &field, const cv::Mat &matrix) {
    cv::Mat sorted(matrix.size(), matrix.type());
    for (int i = 0; i < matrix.rows; ++i) matrix.row(order[i]).copyTo(sorted.row(i));
    out.write(name + field, sorted);
  };
  write("Points", points);
  write("Normals", normals);
  if (!colors.empty()) write("Colors", colors);
}

void pointVolume(Fixtures &f) {
  const CameraFixtures out{f, "ptcloud/"};
  const auto settings = volumeSettings(out);
  const cv::Mat pose = cv::Mat::eye(4, 4, CV_32F);
  const cv::Mat smaller = cv::Mat_<float>({3, 3}, {16, 0, 4.5f, 0, 17, 3.5f, 0, 0, 1});
  const cv::Mat depth(24, 32, CV_32F, cv::Scalar(1.03125));
  const cv::Mat image(24, 32, CV_32FC3, cv::Scalar(41, 96, 182));
  out.write("volumeDepth", depth);
  out.write("volumeImage", image);
  out.write("smallerK", smaller);

  cv::Volume volume(cv::VolumeType::TSDF, settings);
  volume.integrate(depth, pose);
  cv::Mat points, normals, colors, bounds;
  volume.raycast(pose, points, normals);
  out.write("rays", points);
  out.write("rayNormals", normals);
  volume.raycast(pose, 8, 10, smaller, points, normals);
  out.write("smallRays", points);
  out.write("smallNormals", normals);
  volume.fetchPointsNormals(points, normals);
  orderedSurface(out, "volumeSurface", points, normals);
  const cv::Mat samples = cv::Mat_<cv::Vec4f>({3, 1}, {{0, 0, 1, 0}, {0.125f, -0.125f, 1, 0}, {-0.25f, 0.1f, 1, 0}});
  volume.fetchNormals(samples, normals);
  out.write("volumeSamples", samples);
  out.write("sampleNormals", normals);
  volume.getBoundingBox(bounds, cv::Volume::VOLUME_UNIT);
  out.write("volumeBounds", bounds);
  const int visible = volume.getVisibleBlocks();
  const auto units = volume.getTotalVolumeUnits();
  volume.reset();
  cv::Mat cleared, clearedNormals;
  volume.fetchPointsNormals(cleared, clearedNormals);

  cv::Volume color(cv::VolumeType::ColorTSDF, settings);
  color.integrate(cv::OdometryFrame(depth, image), pose);
  color.raycast(pose, points, normals, colors);
  out.write("colorRays", points);
  out.write("colorNormals", normals);
  out.write("colorsRaycast", colors);
  color.reset();
  color.integrate(depth, image, pose);
  color.raycast(pose, 8, 10, smaller, points, normals, colors);
  out.write("colorSmallRays", points);
  out.write("colorSmallNormals", normals);
  out.write("colorSmall", colors);
  color.fetchPointsNormalsColors(points, normals, colors);
  orderedSurface(out, "colored", points, normals, colors);

  cv::VolumeSettings hashSettings(cv::VolumeType::HashTSDF);
  hashSettings.setVolumeResolution(cv::Vec3i(4, 4, 4));
  cv::Volume hash(cv::VolumeType::HashTSDF, hashSettings);
  hash.setEnableGrowth(false);
  const bool disabled = hash.getEnableGrowth();
  hash.setEnableGrowth(true);
  out.values("volumeState", {double(visible), double(units), double(cleared.empty()), double(clearedNormals.empty()),
                             double(disabled), double(hash.getEnableGrowth())});
}

}  // namespace generated
