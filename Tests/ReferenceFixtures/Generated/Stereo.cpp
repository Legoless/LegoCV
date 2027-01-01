#include "Bindings.hpp"

#include <opencv2/stereo.hpp>

namespace generated {

static void matchers(Fixtures &f) {
  // A textured, rectified pair with four pixels of horizontal disparity.
  cv::Mat left(24, 56, CV_8U), right(left.size(), left.type());
  for (int y = 0; y < left.rows; ++y) {
    for (int x = 0; x < left.cols; ++x) {
      auto texture = [y](int u) { return uchar((u * 73 + y * 31 + u * y * 5 + u * u * 7) % 251); };
      left.at<uchar>(y, x) = texture(x);
      right.at<uchar>(y, x) = texture(x + 4);
    }
  }
  f.write("Generated/stereo/left", left);
  f.write("Generated/stereo/right", right);
  numbers(f, "stereo/filters", {double(cv::StereoBM::PREFILTER_XSOBEL), double(cv::StereoSGBM::MODE_SGBM_3WAY)});
  auto bm = cv::StereoBM::create();
  numbers(f, "stereo/bmDefaults", {double(bm->getNumDisparities()), double(bm->getBlockSize()),
                                    double(bm->getPreFilterType()), double(bm->getPreFilterCap())});
  bm->setMinDisparity(1);
  bm->setNumDisparities(16);
  bm->setBlockSize(7);
  bm->setSpeckleWindowSize(3);
  bm->setSpeckleRange(2);
  bm->setDisp12MaxDiff(1);
  bm->setPreFilterType(cv::StereoBM::PREFILTER_NORMALIZED_RESPONSE);
  bm->setPreFilterSize(9);
  bm->setPreFilterCap(27);
  bm->setTextureThreshold(4);
  bm->setUniquenessRatio(6);
  bm->setSmallerBlockSize(5);
  bm->setROI1({1, 2, 52, 20});
  bm->setROI2({2, 1, 53, 21});
  const auto a = bm->getROI1(), b = bm->getROI2();
  const auto roi = cv::getValidDisparityROI(a, b, 1, 16, 7);
  const std::vector<int> settings{
      bm->getMinDisparity(), bm->getNumDisparities(), bm->getBlockSize(), bm->getSpeckleWindowSize(),
      bm->getSpeckleRange(), bm->getDisp12MaxDiff(), bm->getPreFilterType(), bm->getPreFilterSize(),
      bm->getPreFilterCap(), bm->getTextureThreshold(), bm->getUniquenessRatio(), bm->getSmallerBlockSize(),
      a.x, a.y, a.width, a.height, b.x, b.y, b.width, b.height, roi.x, roi.y, roi.width, roi.height,
      cv::StereoMatcher::DISP_SHIFT, cv::StereoMatcher::DISP_SCALE};
  numbers(f, "stereo/bmSettings", {settings.begin(), settings.end()});
  // Define the pixels outside the matching regions even if the kernel leaves them alone.
  cv::Mat disparity = cv::Mat::zeros(left.size(), CV_16S);
  bm->compute(left, right, disparity);
  f.write("Generated/stereo/bm", disparity);

  auto sgbm = cv::StereoSGBM::create(0, 16, 3, 10, 40, 2, 11, 5, 0, 2);
  const std::vector<int> initial{
      sgbm->getMinDisparity(), sgbm->getNumDisparities(), sgbm->getBlockSize(), sgbm->getP1(), sgbm->getP2(),
      sgbm->getDisp12MaxDiff(), sgbm->getPreFilterCap(), sgbm->getUniquenessRatio(), sgbm->getSpeckleWindowSize(),
      sgbm->getSpeckleRange(), sgbm->getMode()};
  numbers(f, "stereo/sgbmInitial", {initial.begin(), initial.end()});
  sgbm->setP1(24);
  sgbm->setP2(96);
  sgbm->setPreFilterCap(31);
  sgbm->setUniquenessRatio(7);
  sgbm->setMode(cv::StereoSGBM::MODE_HH);
  numbers(f, "stereo/sgbmSettings", {double(sgbm->getP1()), double(sgbm->getP2()), double(sgbm->getPreFilterCap()),
                                     double(sgbm->getUniquenessRatio()), double(sgbm->getMode())});
  sgbm->compute(left, right, disparity);
  f.write("Generated/stereo/sgbm", disparity);
}

static void disparities(Fixtures &f) {
  cv::Mat d = cv::Mat_<short>({3, 6}, {16, 17, 16, 48, 48, 2, 16, 60, 16, 49, 48, 48, 15, 17, 15, 32, 32, 47});
  f.write("Generated/stereo/speckled", d);
  cv::Mat other = d.clone(), scratch = cv::Mat::zeros(1, 192, CV_8U);
  cv::filterSpeckles(d, -16, 2, 2);
  cv::filterSpeckles(other, -16, 2, 2, scratch);
  f.write("Generated/stereo/clean", d);
  f.write("Generated/stereo/cleanWithBuffer", other);
  f.write("Generated/stereo/scratch", scratch);

  // Isolated disparities never use the wavefront stack. Let OpenCV size the
  // workspace first, then initialize every byte before capturing the reference.
  cv::Mat isolated(6, 8, CV_16S);
  for (int i = 0; i < 48; ++i) isolated.at<short>(i) = short(i * 2);
  cv::Mat workspace, filtered = isolated.clone();
  cv::filterSpeckles(filtered, -16, 1, 0, workspace);
  for (int fill : {0, 90}) {
    workspace.setTo(fill);
    filtered = isolated.clone();
    cv::filterSpeckles(filtered, -16, 1, 0, workspace);
    f.write(fill ? "Generated/stereo/reusedWorkspace" : "Generated/stereo/newWorkspace", workspace);
  }
  f.write("Generated/stereo/isolatedFiltered", filtered);

  cv::Mat conflict = cv::Mat_<short>({1, 10}, {0, 0, 0, 0, 16, 16, 16, 48, 16, 16});
  const cv::Mat cost = cv::Mat_<int>({1, 10}, {0, 0, 0, 0, 4, 9, 2, 1, 5, 6});
  cv::validateDisparity(conflict, cost, 0, 4);
  f.write("Generated/stereo/validated", conflict);
  const cv::Mat disparity = cv::Mat_<float>({2, 3}, {-1, 1.5, 2, 3.25, 4, 5});
  const cv::Mat q = cv::Mat_<double>({4, 4}, {1, 0, 0, -2, 0, 1, 0, -3, 0, 0, 0, 60, 0, 0, 4, 0});
  cv::Mat cloud;
  cv::reprojectImageTo3D(disparity, cloud, q, true, CV_32F);
  f.write("Generated/stereo/reprojected", cloud);
}

void stereo(Fixtures &f) {
  matchers(f);
  disparities(f);
  const cv::Mat k1 = cv::Mat_<double>({3, 3}, {145, 0, 79, 0, 153, 55, 0, 0, 1});
  const cv::Mat k2 = cv::Mat_<double>({3, 3}, {155, 0, 82, 0, 149, 63, 0, 0, 1});
  const cv::Mat d1 = cv::Mat_<double>({4, 1}, {-0.03, 0.002, 0.0007, -0.0002});
  const cv::Mat d2 = cv::Mat_<double>({4, 1}, {-0.01, 0.003, -0.0003, 0.0004});
  const cv::Mat r = cv::Mat_<double>({3, 1}, {0.01, -0.03, 0.002});
  const cv::Mat t = cv::Mat_<double>({3, 1}, {-0.25, 0.003, -0.012});
  cv::Mat r1, r2, p1, p2, q;
  cv::Rect a, b;
  auto write = [&](const std::string &name) {
    const std::string prefix = "Generated/stereo/" + name;
    f.write(prefix + "R1", r1);
    f.write(prefix + "R2", r2);
    f.write(prefix + "P1", p1);
    f.write(prefix + "P2", p2);
    f.write(prefix + "Q", q);
  };
  cv::stereoRectify(k1, d1, k2, d2, {160, 120}, r, t, r1, r2, p1, p2, q, cv::STEREO_ZERO_DISPARITY,
                    0.35, {144, 116}, &a, &b);
  write("pinhole");
  numbers(f, "stereo/rects", {double(a.x), double(a.y), double(a.width), double(a.height),
                               double(b.x), double(b.y), double(b.width), double(b.height)});
  cv::fisheye::stereoRectify(k1, d1, k2, d2, {160, 120}, r, t, r1, r2, p1, p2, q, 0, {172, 124}, 0.4, 1.1);
  write("fisheye");

  const cv::Mat first = cv::Mat_<float>({6, 2}, {12, 22, 38, 48, 72, 10, 120, 71, 133, 16, 60, 94});
  const cv::Mat second = cv::Mat_<float>({6, 2}, {9, 24, 30, 50, 67, 12, 118, 73, 127, 18, 56, 96});
  const cv::Mat fundamental = cv::Mat_<double>({3, 3}, {0, 0, 0, 0, 0, 1, 0, -1, -2});
  cv::Mat h1, h2;
  const bool ok = cv::stereoRectifyUncalibrated(first, second, fundamental, {160, 120}, h1, h2);
  numbers(f, "stereo/uncalibrated", {double(ok)});
  f.write("Generated/stereo/H1", h1);
  f.write("Generated/stereo/H2", h2);
}

}  // namespace generated
