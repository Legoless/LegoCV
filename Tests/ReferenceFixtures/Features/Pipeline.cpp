#include "Checks.hpp"

#include <opencv2/features.hpp>
#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>

namespace generated {
namespace {

void homography(Fixtures &f) {
  // Overlap two crops. One pyramid level keeps keypoint locations integral.
  const cv::Mat left = f.corners(cv::Rect(0, 0, 184, 148));
  const cv::Mat right = f.corners(cv::Rect(11, 7, 184, 148));
  const auto detector = cv::ORB::create(100, 1.2f, 1, 21);
  std::vector<cv::KeyPoint> a, b;
  cv::Mat da, db;
  detector->detectAndCompute(left, cv::noArray(), a, da);
  detector->detectAndCompute(right, cv::noArray(), b, db);
  std::vector<cv::DMatch> matches;
  cv::BFMatcher(detector->defaultNorm(), true).match(da, db, matches);
  std::vector<int> from, to;
  for (const auto &match : matches) {
    if (match.distance != 0) continue;
    from.push_back(match.queryIdx);
    to.push_back(match.trainIdx);
  }
  std::vector<cv::Point2f> src, dst;
  cv::KeyPoint::convert(a, src, from);
  cv::KeyPoint::convert(b, dst, to);
  CV_Assert(src.size() >= 8 && src.size() == dst.size());
  cv::Mat mask;
  auto h = cv::findHomography(src, dst, cv::RANSAC, 0.25, mask, 180, 0.98);
  f.write("features/map", h);
  f.write("features/inliers", mask);
  cv::UsacParams params;
  params.threshold = 0.375;
  params.randomGeneratorState = 65;
  h = cv::findHomography(src, dst, mask, params);
  f.write("features/usacMap", h);
  f.write("features/usacInliers", mask);

  // Deliberately break a match. A plain least-squares fit includes it.
  dst[0] = {600, -200};
  const auto plain = cv::findHomography(src, dst, 0, 0.25, mask);
  h = cv::findHomography(src, dst, cv::RANSAC, 0.25, mask, 180, 0.98);
  CV_Assert(cv::norm(plain, h, cv::NORM_INF) > 1);
  CV_Assert(!mask.at<uchar>(0) && cv::countNonZero(mask) == int(src.size()) - 1);
  f.write("features/robustMap", h);
  f.write("features/robustInliers", mask);
}

void suppliedPoints(Fixtures &f) {
  const auto detector = cv::ORB::create(20, 1.2f, 1);
  std::vector<cv::KeyPoint> detected, empty;
  cv::Mat rows, none;
  detector->detectAndCompute(f.corners, cv::noArray(), detected, rows);
  detector->detectAndCompute(f.corners, cv::noArray(), empty, none, true);
  CV_Assert(!detected.empty() && empty.empty() && none.empty());
  numbers(f, "features/provided", {double(detected.size()), double(rows.rows), double(empty.size()), double(none.empty())});
  std::vector<cv::KeyPoint> supplied{{60, 53, 31, 45}, {124, 99, 31, 120}};
  detector->detectAndCompute(f.corners, cv::noArray(), supplied, rows, true);
  CV_Assert(supplied.size() == 2 && rows.rows == 2);
  f.write("features/supplied", rows);
}

void drawing(Fixtures &f) {
  const cv::Mat a = f.scene(cv::Rect(0, 0, 40, 35));
  const cv::Mat b = f.scene(cv::Rect(22, 16, 36, 30));
  const std::vector<cv::KeyPoint> p{{7, 11, 6, 40}, {22, 25, 9, 130}, {32, 5, 5, 270}};
  const std::vector<cv::KeyPoint> q{{15, 20, 7, 20}, {10, 5, 3}, {28, 12, 4}};
  const std::vector<cv::DMatch> matches{{0, 1, 2.f}, {1, 2, 1.f}, {2, 0, 3.f}};
  const cv::Scalar color(23, 171, 209), single(128, 31, 74);
  cv::Mat out;
  cv::drawKeypoints(a, p, out, color, cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
  f.write("features/keys", out);
  cv::drawMatches(a, p, b, q, matches, out, color, single, {1, 0, 1});
  f.write("features/matches", out);
  cv::drawMatches(a, p, b, q, matches, out, 3, single, color, {0, 1, 1},
                  cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
  f.write("features/thick", out);
  const std::vector<std::vector<cv::DMatch>> pairs{{matches[1], matches[2]}, {matches[0]}};
  cv::drawMatches(a, p, b, q, pairs, out, color, single, {{1, 0}, {1}});
  f.write("features/pairs", out);
  cv::drawMatches(a, p, b, q, std::vector<cv::DMatch>{}, out, color, single);
  f.write("features/noMatches", out);
  std::vector<cv::Point2f> points;
  cv::KeyPoint::convert(std::vector<cv::KeyPoint>{}, points);
  numbers(f, "features/empty", {double(points.size())});
}

}  // namespace

void featurePipeline(Fixtures &f) {
  cv::Mat corners, quality;
  cv::Mat mask = cv::Mat::zeros(f.corners.size(), CV_8U);
  mask(cv::Rect(35, 29, 100, 91)).setTo(255);
  f.write("features/mask", mask);
  cv::goodFeaturesToTrack(f.corners, corners, 15, 0.04, 9);
  f.write("features/minEigen", corners);
  cv::cornerSubPix(f.corners, corners, {3, 5}, {-1, -1}, {cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 15, 0.01});
  f.write("features/refined", corners);
  cv::goodFeaturesToTrack(f.corners, corners, 11, 0.05, 8, mask, 5, 3, true, 0.06);
  f.write("features/harris", corners);
  cv::goodFeaturesToTrack(f.corners, corners, 9, 0.02, 7, mask, quality, 3, 5);
  f.write("features/ranked", corners);
  f.write("features/quality", quality);
  homography(f);
  suppliedPoints(f);
  drawing(f);
}

}  // namespace generated
