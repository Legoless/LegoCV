#include "Fixtures.hpp"

#include <opencv2/features.hpp>

void features(Fixtures &f) {
  std::vector<cv::KeyPoint> points;
  cv::Mat descriptors;
  cv::ORB::create(60)->detectAndCompute(f.corners, cv::noArray(), points, descriptors);
  cv::Mat table(static_cast<int>(points.size()), 7, CV_32F);
  for (int i = 0; i < table.rows; ++i) {
    const cv::KeyPoint &p = points[static_cast<size_t>(i)];
    const float row[] = {p.pt.x, p.pt.y, p.size, p.angle, p.response, float(p.octave), float(p.class_id)};
    for (int c = 0; c < 7; ++c) table.at<float>(i, c) = row[c];
  }
  f.write("features/ORB-keypoints", table);
  f.write("features/ORB-descriptors", descriptors);
}
