#include "Bindings.hpp"

#include <opencv2/geometry.hpp>
#include <opencv2/photo.hpp>
#include <opencv2/ptcloud.hpp>
#include <opencv2/stereo.hpp>

namespace generated {

/// With three observations the iterative solver requires an initial estimate. The full set
/// of twelve observations also supports the pinhole and fisheye RANSAC paths.
static void poses(Fixtures &f) {
  const cv::Mat k = cv::Mat_<double>({3, 3}, {180, 0, 86, 0, 168, 69, 0, 0, 1});
  const cv::Mat d = cv::Mat_<double>({4, 1}, {-0.03, 0.008, -0.0004, 0.0007});
  const cv::Mat r = cv::Mat_<double>({3, 1}, {0.17, -0.09, 0.06});
  const cv::Mat t = cv::Mat_<double>({3, 1}, {0.25, -0.17, 5.2});
  const cv::Mat world = cv::Mat_<cv::Vec3d>({12, 1}, {
      {-1, -0.5, 0.3}, {0.8, 0.25, -0.6}, {-0.35, 1.1, 0.8}, {1.4, -0.4, 1.2},
      {0.3, -1.2, 0.1}, {-1.3, 0.8, -0.3}, {0.6, 0.7, 0.6}, {0.9, -0.9, -0.7},
      {-0.7, -0.3, 1.5}, {-1, 1.3, 0.7}, {1.1, 1.05, 0.2}, {0.4, 0.15, 1.3}});
  const cv::Mat guessR = cv::Mat_<double>({3, 1}, {0.20, -0.11, 0.04});
  const cv::Mat guessT = cv::Mat_<double>({3, 1}, {0.23, -0.12, 5.0});
  f.write("Generated/poseCamera", k);
  f.write("Generated/poseDistortion", d);
  f.write("Generated/poseWorld", world);
  f.write("Generated/poseGuessR", guessR);
  f.write("Generated/poseGuessT", guessT);
  cv::Mat image, fish, inliers;
  cv::projectPoints(world, r, t, k, d, image);
  cv::fisheye::projectPoints(world, fish, r, t, k, d);
  f.write("Generated/poseImage", image);
  f.write("Generated/poseFishImage", fish);
  cv::Mat second, mask;
  cv::projectPoints(world, r, t + cv::Mat(cv::Vec3d(0.4, 0, 0)), k, d, second);
  f.write("Generated/poseSecondImage", second);
  cv::UsacParams params;
  params.sampler = cv::SAMPLING_PROSAC;
  cv::Mat camera = k.clone(), rv, tv;
  const bool solvedUSAC = cv::solvePnPRansac(world, image, camera, d, rv, tv, mask, params);
  std::vector<double> sizes{double(cv::findHomography(image, image, mask, params).rows),
                            double(cv::estimateAffine2D(image, image, mask, params).rows),
                            double(cv::findFundamentalMat(image, second, mask, params).rows), double(solvedUSAC),
                            double(cv::findEssentialMat(image, second, camera, camera, d, d, mask, params).rows)};
  for (auto method : {cv::SAMPLING_NAPSAC, cv::SAMPLING_PROGRESSIVE_NAPSAC, cv::SAMPLING_UNIFORM}) {
    params.sampler = method;
    if (method == cv::SAMPLING_UNIFORM) params.loMethod = cv::LOCAL_OPTIM_GC;
    sizes.push_back(cv::findEssentialMat(image, second, camera, camera, cv::Mat(), cv::Mat(), mask, params).rows);
  }
  numbers(f, "usacModels", sizes);
  const cv::Mat fundamental = cv::Mat_<double>({3, 3}, {0, 0, 0, 0, 0, 1, 0, -1, 0});
  cv::Mat h1, h2;
  CV_Assert(cv::stereoRectifyUncalibrated(image, image, fundamental, {160, 120}, h1, h2));
  for (bool wide : {false, true}) {
    const std::string prefix = wide ? "Generated/poseFish" : "Generated/pose";
    const cv::Mat &pixels = wide ? fish : image;
    cv::Mat rotation = guessR.clone(), translation = guessT.clone();
    const cv::Mat three = world.rowRange(0, 3), projected = pixels.rowRange(0, 3);
    const bool solved = wide ? cv::fisheye::solvePnP(three, projected, k, d, rotation, translation, true)
                             : cv::solvePnP(three, projected, k, d, rotation, translation, true);
    CV_Assert(solved);
    f.write(prefix + "MinimalR", rotation);
    f.write(prefix + "MinimalT", translation);
    guessR.convertTo(rotation, CV_32F);
    rotation.convertTo(rotation, CV_64F);
    translation = guessT.clone();
    const bool consensus = wide ? cv::fisheye::solvePnPRansac(world, pixels, k, d, rotation, translation, true, 100, 8, 0.99, inliers)
                                : cv::solvePnPRansac(world, pixels, k, d, rotation, translation, true, 100, 8, 0.99, inliers);
    CV_Assert(consensus && inliers.total() == world.total());
    f.write(prefix + "RobustR", rotation);
    f.write(prefix + "RobustT", translation);
  }

  // Only the status and the inlier list are defined when unseeded RANSAC fails.
  const cv::Mat points = cv::Mat::zeros(6, 1, CV_32FC3), pixels = cv::Mat::zeros(6, 1, CV_32FC2);
  cv::Mat rotation, translation;
  const bool pin = cv::solvePnPRansac(points, pixels, k, d, rotation, translation, false, 1, 8, 0.99, inliers, cv::SOLVEPNP_P3P);
  const bool empty = inliers.empty();
  const bool wide = cv::fisheye::solvePnPRansac(points, pixels, k, d, rotation, translation, false, 1, 8, 0.99, inliers, cv::SOLVEPNP_P3P);
  numbers(f, "poseFailure", {double(pin), double(empty), double(wide), double(inliers.empty())});
}

static void depthInputs(Fixtures &f) {
  cv::OdometrySettings settings;
  settings.setIterCounts(std::vector<int>{7, 5, 3, 2});
  settings.setMinGradientMagnitudes(std::vector<float>{1.25f, 2.5f, 3.75f, 4});
  std::vector<int> counts;
  std::vector<float> gradients;
  settings.getIterCounts(counts);
  settings.getMinGradientMagnitudes(gradients);
  std::vector<double> levels(counts.begin(), counts.end());
  levels.insert(levels.end(), gradients.begin(), gradients.end());
  numbers(f, "pyramidLevels", levels);

  const cv::Mat k = cv::Mat_<float>({3, 3}, {9, 0, 4, 0, 11, 3, 0, 0, 1});
  const cv::Mat pose = cv::Mat::eye(4, 4, CV_32F);
  cv::Mat depth(8, 10, CV_16U), registered, sparse;
  for (int y = 0; y < depth.rows; ++y)
    for (int x = 0; x < depth.cols; ++x) depth.at<ushort>(y, x) = ushort(1000 + 10 * y + x);
  f.write("Generated/depthCamera", k);
  f.write("Generated/identityPose", pose);
  f.write("Generated/guardDepth", depth);
  cv::registerDepth(k, k, cv::noArray(), pose, depth, depth.size(), registered);
  f.write("Generated/guardRegistered", registered);
  cv::registerDepth(k, k, cv::noArray(), pose, depth, {11, 9}, registered);
  f.write("Generated/guardRegisteredLarger", registered);
  const cv::Mat pixels = cv::Mat_<cv::Vec2f>({2, 1}, {{0, 0}, {9, 7}});
  cv::depthTo3dSparse(depth, k, pixels, sparse);
  f.write("Generated/guardSparse", sparse);
  cv::Mat points, normals, mask, planes;
  cv::depthTo3d(depth, k, points);
  auto computer = cv::RgbdNormals::create(8, 10, CV_32F, k, 3, 50, cv::RgbdNormals::RGBD_NORMALS_METHOD_CROSS_PRODUCT);
  computer->apply(points, normals);
  cv::findPlanes(points, normals, mask, planes, 4, 16);
  CV_Assert(mask.size() == depth.size() && normals.channels() == 4);
}

static void photoInputs(Fixtures &f) {
  const cv::Mat source = f.scene(cv::Rect(6, 5, 24, 20)).clone();
  f.write("Generated/photoSource", source);
  cv::Mat result;
  cv::colorChange(source, cv::Mat(), result, 1.3f);
  f.write("Generated/photoColor", result);
  cv::illuminationChange(source, cv::Mat(), result);
  f.write("Generated/photoLight", result);
  cv::textureFlattening(source, cv::Mat(), result);
  f.write("Generated/photoTexture", result);
  cv::seamlessClone(source, source, cv::Mat(), {12, 10}, result, cv::NORMAL_CLONE);
  f.write("Generated/photoClone", result);
  const cv::Mat gray(source.size(), CV_8U, cv::Scalar(1));
  cv::seamlessClone(gray, source, cv::Mat(), {12, 10}, result, cv::NORMAL_CLONE);
  f.write("Generated/photoGrayClone", result);
  cv::Mat wide;
  source.convertTo(wide, CV_16U);
  cv::edgePreservingFilter(wide, result);
  f.write("Generated/photoWideEdge", result);
  cv::stylization(source, result, 5);
  f.write("Generated/photoStyle", result);
  cv::edgePreservingFilter(source, result, cv::NORMCONV_FILTER, 5);
  f.write("Generated/photoEdge", result);

  // Give every channel all 256 intensities so Robertson has a sample at every level.
  cv::Mat ramp(16, 16, CV_8UC3);
  for (int i = 0; i < 256; ++i)
    ramp.at<cv::Vec3b>(i) = cv::Vec3b(i, (i * 17 + 9) % 256, 255 - i);
  const cv::Mat times = cv::Mat_<float>({3, 1}, {0.25f, 0.5f, 1});
  std::vector<cv::Mat> frames(3);
  for (int i = 0; i < 3; ++i) {
    ramp.convertTo(frames[i], CV_8U, times.at<float>(i));
    for (size_t j = 0; j < ramp.total() * ramp.channels(); ++j)
      if (ramp.data[j] && !frames[i].data[j]) frames[i].data[j] = 1;
    f.write("Generated/guardExposure" + std::to_string(i), frames[i]);
  }
  cv::Mat curve;
  cv::createCalibrateRobertson(3)->process(frames, curve, times);
  f.write("Generated/guardResponse", curve);
  cv::createMergeDebevec()->process(frames, result, times);
  f.write("Generated/guardDebevec", result);
  auto linear = cv::createMergeRobertson();
  linear->process(frames, result, times);
  f.write("Generated/guardRobertson", result);
  linear->process(frames, result, times, curve);
  f.write("Generated/guardRadiance", result);
}

void preconditions(Fixtures &f) {
  poses(f);
  depthInputs(f);
  photoInputs(f);
}

}  // namespace generated
