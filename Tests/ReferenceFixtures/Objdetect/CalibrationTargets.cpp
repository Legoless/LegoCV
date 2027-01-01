#include "Checks.hpp"

#include <opencv2/features.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

namespace generated {
namespace {

void chessboard(Fixtures &f) {
  // Opposite parity fixes which end is the origin. Blur supplies a
  // measurable edge profile for the sharpness and subpixel tests.
  const cv::Size size(6, 5);
  cv::Mat image(202, 230, CV_8U, cv::Scalar(247));
  for (int y = 0; y < 6; ++y)
    for (int x = 0; x < 7; ++x)
      if ((x + y) % 2 == 0) image(cv::Rect(24 + x * 26, 23 + y * 26, 26, 26)).setTo(12);
  cv::GaussianBlur(image, image, {5, 5}, 1.05);
  f.write("targets/chess", image);
  cv::Mat corners, marked, meta, edge;
  std::vector<double> results{double(cv::checkChessboard(image, size))};
  const bool found = cv::findChessboardCorners(image, size, corners);
  CV_Assert(found && corners.total() == 30);
  results.push_back(found);
  f.write("targets/corners", corners);
  cv::cvtColor(image, marked, cv::COLOR_GRAY2BGR);
  cv::drawChessboardCorners(marked, size, corners, found);
  f.write("targets/drawing", marked);
  results.push_back(cv::find4QuadCornerSubpix(image, corners, {4, 5}));
  f.write("targets/subpixel", corners);
  results.push_back(cv::findChessboardCornersSB(image, size, corners));
  f.write("targets/sectors", corners);
  results.push_back(cv::findChessboardCornersSB(image, size, corners, cv::CALIB_CB_EXHAUSTIVE, meta));
  CV_Assert(corners.total() == 30 && !meta.empty());
  f.write("targets/exhaustive", corners);
  f.write("targets/meta", meta);
  const auto sharpness = cv::estimateChessboardSharpness(image, size, corners, 0.75f, true, edge);
  f.write("targets/edges", edge);
  numbers(f, "targets/sharpness", {sharpness[0], sharpness[1], sharpness[2], sharpness[3]});
  numbers(f, "targets/found", results);
  // Requiring an origin marker must reject this otherwise valid plain board.
  const bool markedBoard = cv::findChessboardCornersSB(image, size, corners, cv::CALIB_CB_MARKER, meta);
  CV_Assert(!markedBoard && corners.empty() && meta.empty());
  numbers(f, "targets/markerRequired", {double(markedBoard), double(corners.empty()), double(meta.empty())});
}

cv::Mat circles(cv::Size size, bool staggered) {
  cv::Mat image(228, 248, CV_8U, cv::Scalar(255));
  for (int y = 0; y < size.height; ++y) {
    for (int x = 0; x < size.width; ++x) {
      const int u = 36 + (staggered ? (2 * x + y % 2) * 24 : x * 40);
      cv::circle(image, {u, 40 + y * (staggered ? 24 : 42)}, 9, cv::Scalar(0), -1);
    }
  }
  return image;
}

}  // namespace

void calibrationTargets(Fixtures &f) {
  cv::setRNGSeed(104);
  chessboard(f);
  const cv::Size grid(5, 4), alternate(4, 7);
  const auto symmetric = circles(grid, false), asymmetric = circles(alternate, true);
  f.write("targets/grid", symmetric);
  f.write("targets/staggered", asymmetric);
  cv::Mat centers;
  CV_Assert(cv::findCirclesGrid(symmetric, grid, centers));
  f.write("targets/centers", centers);
  cv::CirclesGridFinderParameters p;
  numbers(f, "targets/parameters", {p.densityNeighborhoodSize.width, p.densityNeighborhoodSize.height, p.minDensity,
          double(p.kmeansAttempts), double(p.minDistanceToAddKeypoint), double(p.keypointScale), p.minGraphConfidence,
          p.vertexGain, p.vertexPenalty, p.existingVertexGain, p.edgeGain, p.edgePenalty, p.convexHullFactor,
          p.minRNGEdgeSwitchDist, double(p.gridType), p.squareSize, p.maxRectifiedDistance});
  p.squareSize = 1.5f;
  p.maxRectifiedDistance = 0.625f;
  p.gridType = cv::CirclesGridFinderParameters::ASYMMETRIC_GRID;
  const int flags = cv::CALIB_CB_ASYMMETRIC_GRID | cv::CALIB_CB_CLUSTERING;
  CV_Assert(cv::findCirclesGrid(asymmetric, alternate, centers, flags, cv::SimpleBlobDetector::create(), p));
  f.write("targets/alternateCenters", centers);
  numbers(f, "targets/flags", {cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE,
                               double(flags), cv::CirclesGridFinderParameters::ASYMMETRIC_GRID});
}

}  // namespace generated
