#include "Bindings.hpp"

#include <opencv2/imgproc.hpp>

namespace generated {
namespace {

void convolution(Fixtures &f, const cv::Mat &color, const cv::Mat &gray) {
  using namespace cv;
  Mat kx, ky, out;
  getDerivKernels(kx, ky, 1, 2, 5, true, CV_64F);
  f.write("imgproc/kernelX", kx);
  f.write("imgproc/kernelY", ky);
  f.write("imgproc/gabor", getGaborKernel({7, 5}, 1.6, 0.43, 3.1, 0.6));
  sepFilter2D(color, out, CV_32F, kx, ky, {2, 1}, -3.25, BORDER_REPLICATE);
  f.write("imgproc/separable", out);
  const Mat kernel = Mat_<float>({2, 3}, {1, -2, 3, 0, 1, 2});
  Filter2DParams params;
  params.anchorX = 2;
  params.anchorY = 0;
  params.borderType = BORDER_REFLECT;
  params.ddepth = CV_32F;
  params.scale = 0.25;
  params.shift = -2.5;
  filter2D(gray, out, kernel, params);
  f.write("imgproc/parameterFilter", out);
  boxFilter(color, out, CV_32F, {4, 3}, {1, 2}, false, BORDER_REPLICATE);
  f.write("imgproc/box", out);
  sqrBoxFilter(gray, out, CV_64F, {3, 5}, {2, 1}, true, BORDER_REFLECT_101);
  f.write("imgproc/squaredBox", out);
  blur(gray, out, {5, 3}, {1, 1}, BORDER_REFLECT);
  f.write("imgproc/blur", out);
  medianBlur(color, out, 3);
  f.write("imgproc/median", out);
  bilateralFilter(color, out, 5, 19.5, 2.25, BORDER_REPLICATE);
  f.write("imgproc/bilateral", out);
  stackBlur(color, out, {5, 3});
  f.write("imgproc/stack", out);
  const Mat element = getStructuringElement(MORPH_CROSS, {5, 3}, {1, 2});
  dilate(gray, out, element, {1, 2}, 2, BORDER_CONSTANT, Scalar(31));
  f.write("imgproc/dilated", out);
  Mat small;
  pyrDown(color, small, {7, 5}, BORDER_REFLECT);
  f.write("imgproc/down", small);
  pyrUp(small, out, {13, 9});
  f.write("imgproc/up", out);
  getRectSubPix(gray, {5, 3}, {1.25f, 4.75f}, out, CV_32F);
  f.write("imgproc/subpixel", out);
}

void gradients(Fixtures &f, const cv::Mat &gray) {
  using namespace cv;
  Mat dx, dy, out;
  Sobel(gray, out, CV_32F, 2, 1, 5, 0.5, -4.25, BORDER_REFLECT);
  f.write("imgproc/sobel", out);
  Scharr(gray, out, CV_16S, 0, 1, 1, 3, BORDER_REPLICATE);
  f.write("imgproc/scharr", out);
  Laplacian(gray, out, CV_32F, 3, 0.25, 1.5, BORDER_REPLICATE);
  f.write("imgproc/laplacian", out);
  spatialGradient(gray, dx, dy, 3, BORDER_REPLICATE);
  f.write("imgproc/gradientX", dx);
  f.write("imgproc/gradientY", dy);
  Canny(dx, dy, out, 70, 220, true);
  f.write("imgproc/cannyGradients", out);
  cornerMinEigenVal(gray, out, 3, 5, BORDER_REPLICATE);
  f.write("imgproc/minEigen", out);
  cornerHarris(gray, out, 4, 3, 0.075, BORDER_REFLECT);
  f.write("imgproc/harris", out);
  cornerEigenValsAndVecs(gray, out, 3, 5, BORDER_REPLICATE);
  f.write("imgproc/cornerEigen", out);
  preCornerDetect(gray, out, 3, BORDER_REFLECT);
  f.write("imgproc/preCorner", out);
}

void contrast(Fixtures &f, const cv::Mat &gray) {
  using namespace cv;
  Mat out, wide;
  equalizeHist(gray, out);
  f.write("imgproc/equalized", out);
  gray.convertTo(wide, CV_16U, 239, 31);
  f.write("imgproc/wide", wide);
  auto clahe = createCLAHE();
  clahe->setTilesGridSize({3, 2});
  clahe->setBitShift(4);
  clahe->setClipLimit(2.75);
  const auto grid = clahe->getTilesGridSize();
  numbers(f, "filters/clahe", {double(grid.width), double(grid.height), double(clahe->getBitShift()), clahe->getClipLimit()});
  clahe->apply(wide, out);
  f.write("imgproc/clahe16", out);
  clahe->collectGarbage();
  clahe->apply(wide, out);
  f.write("imgproc/clahe16Again", out);
  medianBlur(wide, out, 5);
  f.write("imgproc/median16", out);
}

}  // namespace

void imageFilters(Fixtures &f) {
  cv::Mat input(11, 17, CV_8U);
  for (int y = 0; y < input.rows; ++y)
    for (int x = 0; x < input.cols; ++x)
      input.at<uchar>(y, x) = static_cast<uchar>((x*x*13 + y*41 + x*y*17 + 3*y*y + 7) % 251);
  f.write("imgproc/parent", input);
  // Swift regions have isolated borders. The native reference uses tightly packed copies.
  const cv::Mat gray = input(cv::Rect(2, 1, 13, 9)).clone();
  const cv::Mat color = f.scene(cv::Rect(9, 8, 13, 9)).clone();
  convolution(f, color, gray);
  gradients(f, gray);
  contrast(f, gray);
}

}  // namespace generated
