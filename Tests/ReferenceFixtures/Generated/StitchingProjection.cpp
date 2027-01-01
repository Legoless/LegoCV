#include "Media.hpp"

#include <opencv2/stitching/detail/autocalib.hpp>
#include <opencv2/stitching/detail/motion_estimators.hpp>
#include <opencv2/stitching/detail/util.hpp>
#include <opencv2/stitching/detail/warpers.hpp>
#include <opencv2/stitching/warpers.hpp>

namespace generated {
namespace {

using namespace cv;
using namespace cv::detail;

void bounds(Fixtures &f) {
  const std::vector<Point> corners{{-3, 5}, {2, -2}};
  const std::vector<Size> sizes{{10, 8}, {7, 11}};
  const std::vector<UMat> images{UMat(sizes[0], CV_8U, Scalar(1)), UMat(sizes[1], CV_8U, Scalar(2))};
  Rect overlap;
  bool found = overlapRoi(corners[0], corners[1], sizes[0], sizes[1], overlap);
  const Rect outer = resultRoi(corners, images);
  CV_Assert(outer == resultRoi(corners, sizes));
  const Rect inner = resultRoiIntersection(corners, sizes);
  const Point tl = resultTl(corners);
  std::vector<double> values{double(found), double(tl.x), double(tl.y), double(stitchingLogLevel())};
  for (const Rect &rect : {overlap, outer, inner})
    values.insert(values.end(), {double(rect.x), double(rect.y), double(rect.width), double(rect.height)});
  std::vector<int> subset;
  setRNGSeed(917);
  selectRandomSubset(4, 17, subset);
  values.insert(values.end(), subset.begin(), subset.end());
  numbers(f, "stitching/regions", values);
}

void intrinsics(Fixtures &f) {
  CameraParams camera;
  camera.focal = 24;
  camera.aspect = 1.25;
  camera.ppx = 9;
  camera.ppy = 7;
  const Mat k = camera.K();
  f.write("stitching/intrinsic", k);
  const Mat rx = Mat_<double>({3, 3}, {1, 0, 0, 0, 0.8, -0.6, 0, 0.6, 0.8});
  const Mat ry = Mat_<double>({3, 3}, {0.96, 0, 0.28, 0, 1, 0, -0.28, 0, 0.96});
  const Mat rz = Mat_<double>({3, 3}, {0.8, -0.6, 0, 0.6, 0.8, 0, 0, 0, 1});
  std::vector<Mat> transforms{k * rx * k.inv(), k * ry * k.inv(), k * rz * k.inv()};
  for (size_t i = 0; i < transforms.size(); ++i)
    f.write("stitching/transform" + std::to_string(i), transforms[i]);
  Mat calibrated;
  CV_Assert(calibrateRotatingCamera(transforms, calibrated));
  f.write("stitching/calibrated", calibrated);

  const Mat k0 = Mat_<double>({3, 3}, {31, 0, 0, 0, 31, 0, 0, 0, 1});
  const Mat k1 = Mat_<double>({3, 3}, {22, 0, 0, 0, 22, 0, 0, 0, 1});
  const Mat homography = k1 * ry * rx * k0.inv();
  f.write("stitching/homography", homography);
  double f0 = 0, f1 = 0;
  bool ok0, ok1;
  focalsFromHomography(homography, f0, f1, ok0, ok1);
  numbers(f, "stitching/focals", {f0, f1, double(ok0), double(ok1)});
  std::vector<Mat> rotations{rz * ry, rz.clone(), rz * ry.t()};
  for (size_t i = 0; i < rotations.size(); ++i) {
    rotations[i].convertTo(rotations[i], CV_32F);
    f.write("stitching/roll" + std::to_string(i), rotations[i]);
  }
  waveCorrect(rotations, WAVE_CORRECT_HORIZ);
  for (size_t i = 0; i < rotations.size(); ++i)
    f.write("stitching/wave" + std::to_string(i), rotations[i]);
}

void projection(Fixtures &f) {
  const Mat k = Mat_<float>({3, 3}, {7.5f, 0, 3.5f, 0, 9.5f, 3, 0, 0, 1});
  const Mat r = Mat_<float>({3, 3}, {0.96f, -0.28f, 0, 0.28f, 0.96f, 0, 0, 0, 1});
  f.write("stitching/K", k);
  f.write("stitching/R", r);
  const Point2f p(2.5f, 4.25f);
  SphericalProjector spherical;
  spherical.scale = 9.5f;
  spherical.setCameraParams(k, r);
  float u, v, x, y;
  spherical.mapForward(p.x, p.y, u, v);
  spherical.mapBackward(u, v, x, y);
  PyRotationWarper warper("plane", 9.5f);
  const float before = warper.getScale();
  warper.setScale(11);
  const auto point = warper.warpPoint(p, k, r);
  const auto inverse = warper.warpPointBackward(point, k, r);
  numbers(f, "stitching/points", {u, v, x, y, before, warper.getScale(), point.x, point.y, inverse.x, inverse.y});

  const Mat image = f.scene(Rect(5, 3, 8, 8)).clone();
  Mat xmap, ymap, warped, back;
  const Rect maps = warper.buildMaps(image.size(), k, r, xmap, ymap);
  const Rect roi = warper.warpRoi(image.size(), k, r);
  const Point corner = warper.warp(image, k, r, INTER_LINEAR, BORDER_REPLICATE, warped);
  warper.warpBackward(warped, k, r, INTER_NEAREST, BORDER_REFLECT, image.size(), back);
  numbers(f, "stitching/warpBounds", {double(maps.x), double(maps.y), double(maps.width), double(maps.height),
                                      double(roi.x), double(roi.y), double(roi.width), double(roi.height),
                                      double(corner.x), double(corner.y)});
  f.write("stitching/xmap", xmap);
  f.write("stitching/ymap", ymap);
  f.write("stitching/warped", warped);
  f.write("stitching/back", back);

  // With a transparent border, remap keeps destination pixels whose source
  // coordinates fall outside the image. This scale leaves holes in both directions.
  PyRotationWarper transparent("plane", 7);
  const auto size = transparent.warpRoi(image.size(), k, r).size();
  Mat forward(size, image.type(), Scalar(221, 54, 132));
  Mat backward(image.size(), image.type(), Scalar(231, 56, 123));
  f.write("stitching/forwardBase", forward);
  f.write("stitching/backwardBase", backward);
  const Point top = transparent.warp(image, k, r, INTER_NEAREST, BORDER_TRANSPARENT, forward);
  transparent.warpBackward(forward, k, r, INTER_NEAREST, BORDER_TRANSPARENT, image.size(), backward);
  numbers(f, "stitching/transparentCorner", {double(top.x), double(top.y)});
  f.write("stitching/transparentForward", forward);
  f.write("stitching/transparentBackward", backward);
}

}  // namespace

void stitchingProjection(Fixtures &f) {
  bounds(f);
  intrinsics(f);
  projection(f);
}

}  // namespace generated
