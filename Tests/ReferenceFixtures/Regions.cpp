#include "Fixtures.hpp"

void regions(Fixtures &f) {
  cv::Mat image = f.scene(cv::Rect(5, 2, 11, 8)).clone();
  f.write("core/beforeRegion", image);
  const cv::Mat patch = f.scene(cv::Rect(14, 19, 5, 3));
  const cv::Mat mask = cv::Mat_<uchar>({3, 5}, {0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0});
  const cv::Rect rect(4, 1, 5, 3);
  patch.copyTo(image(rect), mask);
  f.write("core/region", image);
  f.write("core/savedRegion", image(rect));
  cv::flip(patch, image(rect), 1);
  f.write("core/replacedRegion", image);

  cv::Mat pairs(4, 7, CV_8UC2);
  for (int i = 0; i < 56; ++i) pairs.data[i] = static_cast<uchar>(i);
  pairs(cv::Rect(1, 0, 5, 3)).clone().copyTo(pairs(cv::Rect(2, 1, 5, 3)));
  f.write("core/overlappingRegion", pairs);
}
