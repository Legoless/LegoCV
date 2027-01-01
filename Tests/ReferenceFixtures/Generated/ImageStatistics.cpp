#include "Bindings.hpp"

#include <opencv2/imgproc.hpp>

namespace generated {
namespace {

void accumulation(Fixtures &f, const cv::Mat &a, const cv::Mat &b, const cv::Mat &mask) {
  using namespace cv;
  Mat sum, squares, tilted;
  integral(a, sum, squares, tilted, CV_32S, CV_64F);
  f.write("imgproc/integral", sum);
  f.write("imgproc/squares", squares);
  f.write("imgproc/tilted", tilted);
  Mat dst(a.size(), CV_32FC3, Scalar(3, -5, 7));
  f.write("imgproc/initialSum", dst);
  accumulate(a, dst, mask);
  f.write("imgproc/accumulated", dst);
  accumulateSquare(b, dst, mask);
  f.write("imgproc/accumulatedSquares", dst);
  accumulateProduct(a, b, dst, mask);
  f.write("imgproc/accumulatedProducts", dst);
  accumulateWeighted(a, dst, 0.375, mask);
  f.write("imgproc/accumulatedWeights", dst);
  accumulateWeighted(b, dst, 0.5);
  f.write("imgproc/accumulatedAll", dst);
}

void histograms(Fixtures &f, const cv::Mat &color, const cv::Mat &mask) {
  using namespace cv;
  const Mat gray = f.scene(Rect(47, 21, 13, 9));
  Mat channel;
  extractChannel(gray, channel, 1);
  const std::vector<Mat> images{color, channel};
  const std::vector<int> channels{0, 3}, bins{5, 3};
  const std::vector<float> ranges{0, 128, 72, 132};
  Mat hist, other, back;
  calcHist(images, channels, mask, hist, bins, ranges);
  f.write("imgproc/joint", hist);
  calcHist(images, channels, noArray(), other, bins, ranges);
  f.write("imgproc/jointAll", other);
  const double chi = compareHist(hist, other, HISTCMP_CHISQR);
  const double intersection = compareHist(hist, other, HISTCMP_INTERSECT);
  numbers(f, "filters/histogram", {chi, intersection});
  calcHist(images, channels, noArray(), hist, bins, ranges, true);
  f.write("imgproc/jointAdded", hist);
  calcBackProject(images, channels, hist, back, ranges, 1.5);
  f.write("imgproc/jointBack", back);
}

void correlation(Fixtures &f) {
  using namespace cv;
  Mat source(32, 48, CV_64F, Scalar(0)), moved, window;
  for (int y = 6; y < 25; ++y)
    for (int x = 7; x < 42; ++x)
      source.at<double>(y, x) = (x*x*7 + y*13 + x*y*29) % 97;
  const Mat map = Mat_<double>({2, 3}, {1, 0, -2.25, 0, 1, 1.75});
  warpAffine(source, moved, map, source.size());
  f.write("imgproc/phaseSource", source);
  f.write("imgproc/phaseMoved", moved);
  createHanningWindow(window, source.size(), CV_64F);
  f.write("imgproc/hanning", window);
  double response = 0;
  const Point2d estimate = phaseCorrelate(source, moved, window, &response);
  const Point2d refined = phaseCorrelateIterative(source, moved, 5, 8);
  numbers(f, "filters/correlation", {estimate.x, estimate.y, response, refined.x, refined.y});
}

}  // namespace

void imageStatistics(Fixtures &f) {
  using namespace cv;
  const Mat a = f.scene(Rect(12, 9, 13, 9)).clone(), b = f.scene(Rect(35, 23, 13, 9)).clone();
  Mat mask(a.size(), CV_8U), left(a.size(), CV_32F), right(a.size(), CV_32F);
  for (int y = 0; y < a.rows; ++y)
    for (int x = 0; x < a.cols; ++x) {
      mask.at<uchar>(y, x) = (x + 2*y) % 3 == 0 ? 0 : 255;
      left.at<float>(y, x) = (3 + x) * 0.125f;
      right.at<float>(y, x) = (1 + y) * 0.25f;
    }
  f.write("imgproc/pixelMask", mask);
  accumulation(f, a, b, mask);
  histograms(f, a, mask);
  correlation(f);
  Mat out;
  f.write("imgproc/leftWeights", left);
  f.write("imgproc/rightWeights", right);
  blendLinear(a, b, left, right, out);
  f.write("imgproc/blended", out);
  pyrMeanShiftFiltering(a, out, 2.5, 21.75, 1, TermCriteria(TermCriteria::COUNT | TermCriteria::EPS, 3, 0.75));
  f.write("imgproc/meanShift", out);
  Mat colors(256, 1, CV_8UC3);
  for (int i = 0; i < 256; ++i) colors.at<Vec3b>(i) = Vec3b(255 - i, i / 2, i);
  f.write("imgproc/palette", colors);
  applyColorMap(a, out, colors);
  f.write("imgproc/colored", out);
  Mat y(6, 8, CV_8U), uv(3, 4, CV_8UC2);
  for (int i = 0; i < 48; ++i) y.data[i] = static_cast<uchar>(23 + i * 4);
  for (int i = 0; i < 12; ++i) uv.ptr<Vec2b>()[i] = Vec2b(104 + 4*i, 165 - 3*i);
  f.write("imgproc/luma", y);
  f.write("imgproc/chroma", uv);
  cvtColorTwoPlane(y, uv, out, COLOR_YUV2BGR_NV12);
  f.write("imgproc/nv12", out);
}

}  // namespace generated
