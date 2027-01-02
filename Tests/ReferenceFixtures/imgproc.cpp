#include "Fixtures.hpp"

#include <opencv2/imgproc.hpp>

void imgproc(Fixtures &f) {
  cv::Mat gray, out;
  cv::cvtColor(f.scene, gray, cv::COLOR_BGR2GRAY);
  f.write("imgproc/cvtColor-bgr2gray", gray);
  cv::cvtColor(gray, out, cv::COLOR_GRAY2BGR);
  f.write("imgproc/cvtColor-gray2bgr", out);
  cv::cvtColor(f.scene, out, cv::COLOR_BGR2RGB);
  f.write("imgproc/cvtColor-bgr2rgb", out);

  cv::resize(f.scene, out, cv::Size(33, 25), 0, 0, cv::INTER_NEAREST);
  f.write("imgproc/resize-nearest", out);
  cv::resize(f.scene, out, cv::Size(33, 25), 0, 0, cv::INTER_LINEAR);
  f.write("imgproc/resize-linear", out);
  cv::resize(f.scene, out, cv::Size(101, 70), 0, 0, cv::INTER_CUBIC);
  f.write("imgproc/resize-cubic", out);
  cv::resize(f.scene, out, cv::Size(33, 25), 0, 0, cv::INTER_AREA);
  f.write("imgproc/resize-area", out);

  cv::GaussianBlur(f.scene, out, cv::Size(5, 5), 1.2);
  f.write("imgproc/GaussianBlur-5x5", out);
  cv::GaussianBlur(f.scene, out, cv::Size(7, 3), 1.5, 0.8);
  f.write("imgproc/GaussianBlur-7x3", out);
  // A region in LegoCV is an image of its own, which OpenCV calls an isolated border.
  cv::GaussianBlur(f.scene(cv::Rect(10, 8, 40, 30)), out, cv::Size(5, 5), 1.2, 0,
                   cv::BORDER_DEFAULT | cv::BORDER_ISOLATED);
  f.write("imgproc/GaussianBlur-region", out);

  cv::Canny(gray, out, 50, 150);
  f.write("imgproc/Canny", out);
  cv::Canny(gray, out, 400, 900, 5, true);
  f.write("imgproc/Canny-5-l2", out);
}
