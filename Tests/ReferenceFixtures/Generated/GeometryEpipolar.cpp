#include "CameraFixtures.hpp"

#include <opencv2/geometry.hpp>

namespace generated {

void geometryEpipolar(Fixtures &f) {
  const CameraFixtures out{f, "geometry/"};
  // No non-collinear subset exists. RANSAC creates the mask before it looks for one.
  const cv::Mat repeated = cv::Mat::zeros(16, 2, CV_32F);
  cv::Mat rejected = cv::Mat::zeros(16, 1, CV_8U);
  cv::setRNGSeed(613);
  const auto failed = cv::findFundamentalMat(repeated, repeated, cv::FM_RANSAC, 3, 0.99, rejected);
  out.values("noFundamental", {double(failed.empty())});
  out.write("noFundamentalMask", rejected);

  // Two pinhole views with different depths (no planar degeneracy), followed by
  // a second version with different intrinsics and lens distortion in each eye.
  const cv::Mat k = cv::Mat_<double>({3, 3}, {220, 0, 93, 0, 220, 68, 0, 0, 1});
  const cv::Mat k2 = cv::Mat_<double>({3, 3}, {200, 0, 81, 0, 216, 75, 0, 0, 1});
  const cv::Mat d = cv::Mat_<double>({4, 1}, {-0.03, 0.001, -0.0007, 0.0002});
  const cv::Mat d2 = cv::Mat_<double>({4, 1}, {0.015, -0.005, 0.0002, -0.0004});
  const cv::Mat zero = cv::Mat::zeros(3, 1, CV_64F);
  const cv::Mat rv = cv::Mat_<double>({3, 1}, {-0.035, 0.08, -0.01});
  const cv::Mat t = cv::Mat_<double>({3, 1}, {0.45, 0.03, 0.07});
  cv::Mat scene(24, 1, CV_64FC3);
  for (int i = 0; i < scene.rows; ++i) {
    scene.at<cv::Vec3d>(i, 0) = {(i * 13 % 29 - 14) * 0.09, (i * 7 % 23 - 11) * 0.08, 3.5 + (i * i % 31) * 0.12};
  }
  cv::Mat a, b, distorted1, distorted2, rotation;
  cv::projectPoints(scene, zero, zero, k, cv::noArray(), a);
  cv::projectPoints(scene, rv, t, k, cv::noArray(), b);
  cv::projectPoints(scene, zero, zero, k, d, distorted1);
  cv::projectPoints(scene, rv, t, k2, d2, distorted2);
  cv::Rodrigues(rv, rotation);
  cv::Mat skew = cv::Mat_<double>({3, 3}, {0, -0.07, 0.03, 0.07, 0, -0.45, -0.03, 0.45, 0});
  const cv::Mat essential = skew * rotation;
  const cv::Mat fundamental = k.inv().t() * essential * k.inv();
  cv::Mat contaminated = b.clone();
  contaminated.at<cv::Vec2d>(3, 0) += cv::Vec2d(-9, 21);
  out.write("K1", k);
  out.write("K2", k2);
  out.write("D1", d);
  out.write("D2", d2);
  out.write("left", a);
  out.write("right", b);
  out.write("contaminated", contaminated);
  out.write("distorted1", distorted1);
  out.write("distorted2", distorted2);
  out.write("essential", essential);
  out.write("fundamental", fundamental);

  cv::UsacParams params;
  params.randomGeneratorState = 231;
  params.threshold = 0.35;
  cv::setRNGSeed(613);
  cv::Mat mask;
  auto model = [&](const std::string &name, const cv::Mat &result) {
    out.write(name, result);
    out.write(name + "Mask", mask);
  };
  model("eight", cv::findFundamentalMat(a, b, cv::FM_8POINT, 0.4, 0.95, 80, mask));
  model("robustF", cv::findFundamentalMat(a, contaminated, cv::FM_RANSAC, 3.0, 0.99, mask));
  model("usacF", cv::findFundamentalMat(a, contaminated, mask, params));
  model("pinholeE", cv::findEssentialMat(a, contaminated, k, cv::RANSAC, 0.98, 0.4, 150, mask));
  model("focalE", cv::findEssentialMat(a, b, 220, {93, 68}, cv::RANSAC, 0.999, 1, 1000, mask));
  model("pairE", cv::findEssentialMat(distorted1, distorted2, k, d, k2, d2, cv::RANSAC, 0.999, 1, mask));
  model("usacE", cv::findEssentialMat(distorted1, distorted2, k, k2, d, d2, mask, params));

  cv::Mat r1, r2, direction;
  cv::decomposeEssentialMat(essential, r1, r2, direction);
  out.write("candidateR1", r1);
  out.write("candidateR2", r2);
  out.write("direction", direction);

  const cv::Mat maskInput = (cv::Mat_<uchar>({24, 1}, {1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1,
                                                       1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1}));
  out.write("poseMask", maskInput);
  cv::Mat e, r, translation, points;
  std::vector<double> counts;
  auto pose = [&](const std::string &name, int count, bool masked) {
    counts.push_back(count);
    out.write(name + "R", r);
    out.write(name + "T", translation);
    if (masked) out.write(name + "Mask", mask);
  };
  pose("pair", cv::recoverPose(distorted1, distorted2, k, d, k2, d2, e, r, translation), false);
  out.write("pairRecoveredE", e);
  mask = maskInput.clone();
  pose("pairMasked", cv::recoverPose(distorted1, distorted2, k, d, k2, d2, e, r, translation, cv::RANSAC,
                                     0.99, 0.6, mask), true);
  out.write("pairMaskedE", e);
  pose("single", cv::recoverPose(essential, a, b, k, r, translation), false);
  mask = maskInput.clone();
  pose("singleMasked", cv::recoverPose(essential, a, b, k, r, translation, mask), true);
  pose("focal", cv::recoverPose(essential, a, b, r, translation, 220, {93, 68}), false);
  mask = maskInput.clone();
  pose("focalMasked", cv::recoverPose(essential, a, b, r, translation, 220, {93, 68}, mask), true);
  pose("near", cv::recoverPose(essential, a, b, k, r, translation, 12.0, cv::noArray(), points), false);
  out.write("nearPoints", points);
  mask = maskInput.clone();
  pose("nearMasked", cv::recoverPose(essential, a, b, k, r, translation, 12.0, mask, points), true);
  out.write("nearMaskedPoints", points);
  out.values("poseCounts", counts);

  cv::Mat p1, p2, lines, homogeneous;
  cv::hconcat(k, zero, p1);
  cv::hconcat(k * rotation, k * t, p2);
  out.write("viewMatrix1", p1);
  out.write("viewMatrix2", p2);
  cv::computeCorrespondEpilines(b, 2, fundamental, lines);
  out.write("lines", lines);
  cv::triangulatePoints(p1, p2, a, b, homogeneous);
  out.write("triangulated", homogeneous);
  cv::Mat row1 = a.reshape(2, 1), row2 = contaminated.reshape(2, 1), new1, new2;
  out.write("row1", row1);
  out.write("row2", row2);
  cv::correctMatches(fundamental, row1, row2, new1, new2);
  out.write("new1", new1);
  out.write("new2", new2);
  const cv::Mat pt1 = cv::Mat_<double>({3, 1}, {47, 21, 1});
  const cv::Mat pt2 = cv::Mat_<double>({3, 1}, {55, 24, 1});
  out.values("sampson", {cv::sampsonDistance(pt1, pt2, fundamental)});
}

}  // namespace generated
