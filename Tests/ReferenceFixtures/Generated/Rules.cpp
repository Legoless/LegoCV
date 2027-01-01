#include "Bindings.hpp"

#include <opencv2/features.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/stitching/detail/autocalib.hpp>
#include <opencv2/stitching/detail/util.hpp>

namespace generated {

/// Declarations that hdr_parser drops or that depend on another module being built.
static void recovered(Fixtures &f) {
  cv::Mat source, r;
  cv::cvtColor(f.scene(cv::Rect(5, 3, 16, 16)), source, cv::COLOR_BGR2GRAY);
  const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_CROSS, {3, 3});
  cv::Filter2DParams params;
  params.ddepth = CV_32F;
  params.borderType = cv::BORDER_CONSTANT;
  cv::filter2D(source, r, kernel, params);
  f.write("Generated/filterBorder", r);

  const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
  const cv::aruco::CharucoBoard board({3, 4}, 1, 0.5f, dictionary);
  std::vector<double> nearest;
  for (const auto &lists : {board.getNearestMarkerIdx(), board.getNearestMarkerCorners()})
    for (const auto &list : lists) nearest.insert(nearest.end(), list.begin(), list.end());
  numbers(f, "nearestMarkers", nearest);

  const cv::Mat training = cv::Mat_<float>({4, 2}, {0, 0, 3, 4, 9, 9, -5, 2}), query = cv::Mat_<float>({1, 2}, {3, 5});
  std::vector<cv::DMatch> matches;
  cv::FlannBasedMatcher().match(query, training, matches);
  numbers(f, "flannMatch", {double(matches.at(0).trainIdx), matches.at(0).distance});
}

/// Results in non-const references that OpenCV's headers do not mark as outputs.
static void unmarkedOutputs(Fixtures &f) {
  std::vector<float> tilts, rolls;
  cv::AffineFeature::create(cv::ORB::create(), 2, 0)->getViewParams(tilts, rolls);
  std::vector<double> params(tilts.begin(), tilts.end());
  params.insert(params.end(), rolls.begin(), rolls.end());
  numbers(f, "affineViews", params);

  for (const double sign : {1.0, -1.0}) {
    const cv::Mat homography = cv::Mat_<double>({3, 3}, {0.9, -0.1 * sign, 20, 0.2, 1.1, -35, 1e-4, 2e-4, 1});
    double f0 = 0, f1 = 0;
    bool f0Ok = false, f1Ok = false;
    cv::detail::focalsFromHomography(homography, f0, f1, f0Ok, f1Ok);
    numbers(f, sign > 0 ? "focals" : "focalsMirrored", {f0, f1, double(f0Ok), double(f1Ok)});
  }

  cv::Rect roi;
  const bool overlap = cv::detail::overlapRoi({3, 4}, {10, -2}, {20, 30}, {40, 25}, roi);
  numbers(f, "overlapRoi", {double(overlap), double(roi.x), double(roi.y), double(roi.width), double(roi.height)});
}

void rules(Fixtures &f) {
  recovered(f);
  unmarkedOutputs(f);
}

}  // namespace generated
