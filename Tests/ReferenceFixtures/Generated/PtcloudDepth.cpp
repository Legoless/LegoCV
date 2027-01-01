#include "CameraFixtures.hpp"

#include <opencv2/ptcloud/depth.hpp>
#include <opencv2/ptcloud/odometry.hpp>

namespace generated {

static void depthMaps(const CameraFixtures &out) {
  const cv::Mat k = cv::Mat_<float>({3, 3}, {9, 0, 4, 0, 11, 3, 0, 0, 1});
  const cv::Mat other = cv::Mat_<float>({3, 3}, {8, 0, 3, 0, 10, 4, 0, 0, 1});
  const cv::Mat motion = cv::Mat_<float>({4, 4}, {1, 0, 0, 0.13f, 0, 1, 0, -0.02f, 0, 0, 1, 0.04f, 0, 0, 0, 1});
  cv::Mat depth(8, 10, CV_16U), image(depth.size(), CV_8UC3), mask(depth.size(), CV_8U, cv::Scalar(255));
  for (int y = 0; y < depth.rows; ++y) {
    for (int x = 0; x < depth.cols; ++x) {
      depth.at<ushort>(y, x) = ushort(970 + 11 * x + 23 * y + x * y);
      image.at<cv::Vec3b>(y, x) = {uchar(19 * x), uchar(27 * y), uchar(7 * x + 13 * y)};
    }
  }
  mask.at<uchar>(3, 5) = 0;
  depth.at<ushort>(1, 2) = 0;
  out.write("depthK", k);
  out.write("otherK", other);
  out.write("motion", motion);
  out.write("depth", depth);
  out.write("depthImage", image);
  out.write("depthMask", mask);
  cv::Mat registered, scaled, dense, selected, warpedDepth, warpedImage, warpedMask;
  cv::registerDepth(k, other, cv::noArray(), motion, depth, {11, 9}, registered, true);
  out.write("registered", registered);
  cv::rescaleDepth(depth, CV_64F, scaled, 500);
  out.write("scaled", scaled);
  cv::depthTo3d(depth, k, dense);
  out.write("dense", dense);
  cv::depthTo3d(depth, k, selected, mask);
  out.write("selected", selected);
  const cv::Mat pixels = cv::Mat_<cv::Vec2f>({4, 1}, {{0, 0}, {3, 2}, {7, 4}, {9, 7}});
  cv::Mat sparse;
  cv::depthTo3dSparse(depth, k, pixels, sparse);
  out.write("samples", pixels);
  out.write("sparse", sparse);
  cv::depthTo3dSparse(depth, k, pixels.reshape(2, 2), sparse);
  out.write("sparseGrid", sparse);
  cv::warpFrame(scaled, image, mask, motion, k, warpedDepth, warpedImage, warpedMask);
  out.write("warpedDepth", warpedDepth);
  out.write("warpedImage", warpedImage);
  out.write("warpedMask", warpedMask);
  cv::warpFrame(scaled, cv::noArray(), cv::noArray(), motion, k, warpedDepth, cv::noArray(), warpedMask);
  out.write("depthOnlyWarp", warpedDepth);
  out.write("depthOnlyMask", warpedMask);

  auto computer = cv::RgbdNormals::create(4, 6, CV_32F, other, 5, 25, cv::RgbdNormals::RGBD_NORMALS_METHOD_CROSS_PRODUCT);
  computer->setRows(depth.rows);
  computer->setCols(depth.cols);
  computer->setWindowSize(3);
  computer->setK(k);
  computer->cache();
  cv::Mat normals = cv::Mat::zeros(dense.size(), CV_32FC4), camera;
  computer->apply(dense, normals);
  computer->getK(camera);
  out.write("surfaceNormals", normals);
  out.write("normalK", camera);
  out.values("normalSettings", {double(computer->getRows()), double(computer->getCols()),
                                double(computer->getWindowSize()), double(computer->getDepth() == CV_32F),
                                double(computer->getMethod()), double(cv::RGBD_PLANE_METHOD_DEFAULT)});

  cv::Mat sections(16, 20, CV_32F, cv::Scalar(1));
  sections.colRange(12, 20).setTo(1.3);
  cv::Mat surface, planeMask, coefficients;
  cv::depthTo3d(sections, k, surface);
  const cv::Mat perpendicular(16, 20, CV_32FC4, cv::Scalar(0, 0, -1, 0));
  cv::setRNGSeed(81);
  cv::findPlanes(surface, perpendicular, planeMask, coefficients, 4, 16, 0.005);
  CV_Assert(!coefficients.empty());
  out.write("sections", surface);
  out.write("perpendicular", perpendicular);
  out.write("planeMask", planeMask);
  out.write("planeCoefficients", coefficients);
}

static cv::OdometrySettings trackingSettings(const CameraFixtures &out, const cv::Mat &k) {
  cv::OdometrySettings s;
  s.setCameraMatrix(k);
  s.setIterCounts(std::vector<int>{5, 3});
  s.setMinDepth(0.1f);
  s.setMaxDepth(3.5f);
  s.setMaxDepthDiff(0.12f);
  s.setMaxPointsPart(1.f);
  s.setSobelSize(3);
  s.setSobelScale(0.125);
  s.setNormalWinSize(3);
  s.setNormalDiffThreshold(25);
  s.setNormalMethod(cv::RgbdNormals::RGBD_NORMALS_METHOD_CROSS_PRODUCT);
  s.setAngleThreshold(0.4f);
  s.setMaxTranslation(0.2f);
  s.setMaxRotation(12);
  s.setMinGradientMagnitude(7);
  s.setMinGradientMagnitudes(std::vector<float>{5.25f, 8.5f});
  std::vector<int> counts;
  std::vector<float> gradients;
  cv::Mat camera;
  s.getCameraMatrix(camera);
  s.getIterCounts(counts);
  s.getMinGradientMagnitudes(gradients);
  out.write("trackingCamera", camera);
  out.values("counts", {counts.begin(), counts.end()});
  out.values("gradients", {gradients.begin(), gradients.end()});
  out.values("trackingSettings", {s.getMinDepth(), s.getMaxDepth(), s.getMaxDepthDiff(), s.getMaxPointsPart(),
                                  double(s.getSobelSize()), s.getSobelScale(), double(s.getNormalWinSize()),
                                  s.getNormalDiffThreshold(), double(s.getNormalMethod()), s.getAngleThreshold(),
                                  s.getMaxTranslation(), s.getMaxRotation(), s.getMinGradientMagnitude()});
  return s;
}

static void tracking(const CameraFixtures &out) {
  const cv::Mat k = cv::Mat_<float>({3, 3}, {32, 0, 15, 0, 33, 11, 0, 0, 1});
  out.write("trackingK", k);
  const auto settings = trackingSettings(out, k);
  out.values("pyramidKinds", {double(cv::PYR_DIX), double(cv::PYR_DIY), double(cv::PYR_TEXMASK),
                             double(cv::PYR_NORM), double(cv::PYR_NORMMASK), double(cv::N_PYRAMIDS)});
  cv::Mat depth(24, 32, CV_32F), target(depth.size(), CV_32F), image(depth.size(), CV_8U);
  cv::Mat mask(depth.size(), CV_8U, cv::Scalar(255));
  for (int y = 0; y < depth.rows; ++y) {
    for (int x = 0; x < depth.cols; ++x) {
      const float z = 1.f + float((x - 13) * (x - 13) + 2 * (y - 10) * (y - 10) + 7 * ((x + 2 * y) % 9)) / 4096;
      depth.at<float>(y, x) = z;
      target.at<float>(y, x) = z + 1.f / 512;
      image.at<uchar>(y, x) = uchar((x * 19 + y * 31 + 7 * x * y) % 251);
    }
  }
  mask.at<uchar>(5, 8) = 0;
  out.write("trackingDepth", depth);
  out.write("targetDepth", target);
  out.write("trackingImage", image);
  out.write("trackingMask", mask);

  cv::setRNGSeed(142);
  cv::Odometry defaults, color(cv::OdometryType::RGB);
  cv::Odometry depthOnly(cv::OdometryType::DEPTH, settings, cv::OdometryAlgoType::COMMON);
  cv::Odometry both(cv::OdometryType::RGB_DEPTH, settings, cv::OdometryAlgoType::COMMON);
  const bool empty = both.getNormalsComputer().empty();
  cv::OdometryFrame single(depth, image, mask);
  both.prepareFrame(single);
  cv::Mat value;
  single.getImage(value);
  out.write("frameImage", value);
  single.getGrayImage(value);
  out.write("gray", value);
  single.getDepth(value);
  out.write("frameDepth", value);
  single.getProcessedDepth(value);
  out.write("processed", value);
  single.getMask(value);
  out.write("frameMask", value);
  single.getNormals(value);
  out.write("frameNormals", value);
  single.getPyramidAt(value, cv::OdometryFramePyramidType::PYR_DEPTH, 1);
  out.write("pyramid", value);
  const auto computer = both.getNormalsComputer();
  out.values("trackingState", {double(defaults.getNormalsComputer().empty()), double(color.getNormalsComputer().empty()),
                               double(empty), double(single.getPyramidLevels()), double(computer->getRows()),
                               double(computer->getCols()), double(computer->getMethod()),
                               double(cv::OdometryType::RGB_DEPTH), double(cv::OdometryAlgoType::COMMON),
                               double(cv::OdometryFramePyramidType::PYR_DEPTH)});
  cv::OdometryFrame src(depth, image), dst(target, image);
  both.prepareFrames(src, dst);
  cv::Mat transform;
  const bool frames = both.compute(src, dst, transform);
  out.write("frameTransform", transform);
  const bool icp = depthOnly.compute(depth, target, transform);
  out.write("icpTransform", transform);
  const bool rgbd = both.compute(depth, image, target, image, transform);
  out.write("rgbdTransform", transform);
  out.values("computed", {double(frames), double(icp), double(rgbd)});
}

void pointDepth(Fixtures &f) {
  const CameraFixtures out{f, "ptcloud/"};
  depthMaps(out);
  tracking(out);
}

}  // namespace generated
