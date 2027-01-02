#include "Fixtures.hpp"
#include "Features/Checks.hpp"

#include <algorithm>
#include <numeric>
#include <tuple>

#include <opencv2/features.hpp>

void features(Fixtures &f) {
  std::vector<cv::KeyPoint> points;
  cv::Mat descriptors;
  cv::ORB::create(60)->detectAndCompute(f.corners, cv::noArray(), points, descriptors);

  // The order of the points differs between platforms. Sort by (octave, y, x), as the test does,
  // and keep every descriptor with its point.
  std::vector<size_t> order(points.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    const cv::KeyPoint &p = points[a], &q = points[b];
    return std::tie(p.octave, p.pt.y, p.pt.x) < std::tie(q.octave, q.pt.y, q.pt.x);
  });

  cv::Mat table(static_cast<int>(points.size()), 7, CV_32F), sorted(descriptors.size(), descriptors.type());
  for (int i = 0; i < table.rows; ++i) {
    const size_t from = order[static_cast<size_t>(i)];
    const cv::KeyPoint &p = points[from];
    const float row[] = {p.pt.x, p.pt.y, p.size, p.angle, p.response, float(p.octave), float(p.class_id)};
    for (int c = 0; c < 7; ++c) table.at<float>(i, c) = row[c];
    descriptors.row(static_cast<int>(from)).copyTo(sorted.row(i));
  }
  f.write("features/ORB-keypoints", table);
  f.write("features/ORB-descriptors", sorted);
  generated::flann(f);
  generated::featurePipeline(f);
  generated::detectors(f);
  generated::matchers(f);
  generated::neuralFeatures(f);
}
