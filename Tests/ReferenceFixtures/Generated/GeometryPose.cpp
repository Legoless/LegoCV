#include "Bindings.hpp"

#include <opencv2/geometry.hpp>

namespace generated {

void geometryPose(Fixtures &f) {
  // With only three points the iterative solver requires a nonempty initial pose.
  const cv::Mat world = cv::Mat_<double>({3, 3}, {0, 0, 0, 1, 0, 1, 0, 2, -1});
  const cv::Mat image = cv::Mat_<double>({3, 2}, {31, 21, 51, 21, 31, 69});
  const cv::Mat camera = cv::Mat_<double>({3, 3}, {120, 0, 31, 0, 96, 21, 0, 0, 1});
  cv::Mat r = cv::Mat_<double>({3, 1}, {0.01, 0, 0});
  cv::Mat t = cv::Mat_<double>({3, 1}, {0.1, 0, 4.9});
  const bool solved = cv::solvePnP(world, image, camera, cv::noArray(), r, t, true);
  numbers(f, "geometry/initialPose", {double(solved)});
  f.write("Generated/geometry/initialRotation", r);
  f.write("Generated/geometry/initialTranslation", t);
}

}  // namespace generated
