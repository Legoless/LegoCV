#include "Bindings.hpp"

#include <opencv2/features.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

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

void rules(Fixtures &f) {
  recovered(f);
}

}  // namespace generated
