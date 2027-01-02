#include "CameraFixtures.hpp"

#include <opencv2/ptcloud/slam/visual_odometry.hpp>

namespace generated {

static std::vector<double> parameters(const cv::slam::OdometryParams &p) {
  return {double(p.minInitInliers), p.minInitParallaxDeg, double(p.minInitPoints), p.hfRatioThresh,
          p.minGrowthParallaxDeg, p.essentialRansacThresh, p.essentialRansacConfidence, p.pnpReprojThresh,
          double(p.pnpMinInliers), double(p.pnpRansacIters), p.pnpConfidence, p.motionModelRadius,
          p.motionModelRadiusWide, double(p.motionModelMinMatches), p.descProjThresh, double(p.opticalFlowMinInliers),
          double(p.kfMinFrames), double(p.kfMaxFrames), p.kfInlierRatio, double(p.kfMinInliers), p.kfRotThreshDeg,
          p.kfTransThresh, double(p.localMapTopK), double(p.localMapNeighborK), p.localMapRadius};
}

void pointSlam(Fixtures &f) {
  const CameraFixtures out{f, "ptcloud/"};
  // Three fronto-parallel textured strips at different depths give three
  // integer disparities. One ORB level keeps the correspondences repeatable.
  cv::Mat first(120, 168, CV_8U), second(first.size(), CV_8U, cv::Scalar(0));
  cv::RNG noise(458);
  noise.fill(first, cv::RNG::UNIFORM, 0, 256);
  for (int y = 0; y < first.rows; ++y) {
    const int shift = 3 + 3 * (y / 40);
    for (int x = 0; x < first.cols - shift; ++x) second.at<uchar>(y, x) = first.at<uchar>(y, x + shift);
  }
  const cv::Mat camera = cv::Mat_<double>({3, 3}, {145, 0, 84, 0, 145, 60, 0, 0, 1});
  out.write("slamFirst", first);
  out.write("slamSecond", second);
  out.write("slamCamera", camera);
  cv::setRNGSeed(330);
  const auto detector = cv::ORB::create(200, 1.2f, 1, 16, 0, 2, cv::ORB::HARRIS_SCORE, 15, 12);
  const auto matcher = cv::BFMatcher::create(cv::NORM_HAMMING, true);
  cv::slam::OdometryParams params;
  out.values("slamDefaults", parameters(params));
  params.minInitInliers = 12;
  params.minInitParallaxDeg = 0.2;
  params.minInitPoints = 10;
  params.hfRatioThresh = 0.99;
  params.essentialRansacThresh = 0.4;
  auto tracking = cv::slam::VisualOdometry::create(detector, matcher, camera, cv::noArray(), params);
  out.values("slamInitial", parameters(tracking->getParams()));
  params.pnpRansacIters = 250;
  params.pnpReprojThresh = 2.5;
  params.motionModelRadius = 9;
  params.kfMaxFrames = 20;
  params.localMapNeighborK = 3;
  tracking->setParams(params);
  out.values("slamUpdated", parameters(tracking->getParams()));

  std::vector<double> states, poses;
  auto snapshot = [&] {
    const auto trajectory = tracking->getTrajectory();
    states.insert(states.end(), {double(tracking->getState()), double(tracking->getNumKeyframes()),
                                 double(tracking->getNumMapPoints()), double(trajectory.size())});
    const auto last = tracking->getLastPose();
    poses.insert(poses.end(), last.val, last.val + 16);
    for (const auto &pose : trajectory) poses.insert(poses.end(), pose.val, pose.val + 16);
  };
  snapshot();
  const bool a = tracking->processFrame(first);
  snapshot();
  const bool b = tracking->processFrame(second);
  snapshot();
  tracking->reset();
  snapshot();
  out.values("slamProcessed", {double(a), double(b)});
  out.values("slamStates", states);
  out.values("slamPoses", poses);
}

}  // namespace generated
