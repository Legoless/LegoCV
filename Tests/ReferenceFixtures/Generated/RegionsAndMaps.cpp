#include "Bindings.hpp"

#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>

namespace generated {
namespace {

void regionsAndContours(Fixtures &f) {
  using namespace cv;
  Mat binary(14, 21, CV_8U, Scalar());
  rectangle(binary, Rect(2, 1, 8, 7), Scalar(255), FILLED);
  rectangle(binary, Rect(4, 3, 3, 2), Scalar(), FILLED);
  rectangle(binary, Rect(10, 8, 4, 4), Scalar(255), FILLED);
  rectangle(binary, Rect(15, 2, 5, 3), Scalar(255), FILLED);
  f.write("imgproc/islands", binary);

  Mat labels, stats, centers;
  const int count = connectedComponents(binary, labels);
  f.write("imgproc/defaultLabels", labels);
  const int four = connectedComponentsWithStats(binary, labels, stats, centers, 4, CV_16U, CCL_WU);
  f.write("imgproc/fourLabels", labels);
  f.write("imgproc/fourStats", stats);
  f.write("imgproc/fourCenters", centers);
  const int eight = connectedComponentsWithStats(binary, labels, stats, centers);
  f.write("imgproc/eightLabels", labels);
  f.write("imgproc/eightStats", stats);
  f.write("imgproc/eightCenters", centers);
  numbers(f, "regions/counts", {double(count), double(four), double(eight)});
  Mat distances;
  distanceTransform(binary, distances, DIST_L2, DIST_MASK_5);
  f.write("imgproc/euclidean", distances);
  distanceTransform(binary, distances, DIST_L1, DIST_MASK_3, CV_8U);
  f.write("imgproc/manhattan", distances);

  std::vector<std::vector<Point>> regions;
  std::vector<Vec4i> links;
  findContoursLinkRuns(binary, regions, links);
  std::vector<double> runs;
  for (size_t i = 0; i < regions.size(); ++i) {
    runs.push_back(double(regions[i].size()));
    for (const Point &pt : regions[i]) runs.insert(runs.end(), {double(pt.x), double(pt.y)});
    runs.insert(runs.end(), std::begin(links[i].val), std::end(links[i].val));
  }
  numbers(f, "regions/runs", runs);
  findContours(binary, regions, links, RETR_TREE, CHAIN_APPROX_SIMPLE, Point(-3, 7));
  std::vector<double> metrics;
  for (const auto &contour : regions) {
    const auto box = boundingRect(contour);
    metrics.insert(metrics.end(), {contourArea(contour), arcLength(contour, true), double(box.x),
                                  double(box.y), double(box.width), double(box.height)});
  }
  numbers(f, "regions/metrics", metrics);
  Mat mask(binary.rows + 2, binary.cols + 2, CV_8U, Scalar());
  mask.at<uchar>(3, 6) = 39;
  f.write("imgproc/floodSeed", mask);
  Rect bounds;
  const int flags = FLOODFILL_MASK_ONLY | FLOODFILL_FIXED_RANGE | 8 | (5 << 8);
  const int filled = floodFill(binary, mask, {3, 2}, Scalar(13), &bounds, Scalar(), Scalar(), flags);
  f.write("imgproc/floodMask", mask);
  numbers(f, "regions/flood", {double(filled), double(bounds.x), double(bounds.y),
                               double(bounds.width), double(bounds.height)});
}

void segmentation(Fixtures &f) {
  using namespace cv;
  Mat markers(12, 19, CV_32S, Scalar());
  markers.at<int>(4, 3) = 1;
  markers.at<int>(9, 15) = 2;
  markers.at<int>(2, 11) = 3;
  f.write("imgproc/markers", markers);
  watershed(f.scene(Rect(9, 7, 19, 12)), markers);
  f.write("imgproc/basins", markers);

  const Rect rect(5, 3, 12, 10);
  Mat image(18, 24, CV_8UC3), mask, background, foreground;
  for (int y = 0; y < image.rows; ++y)
    for (int x = 0; x < image.cols; ++x) {
      const int i = (x + 2*y) % 5;
      image.at<Vec3b>(y, x) = rect.contains(Point(x, y)) ? Vec3b(181 + i, 26 + 3*i, 72 - i)
                                                     : Vec3b(22 + i, 138 - i, 81 + 2*i);
    }
  f.write("imgproc/segmentation", image);
  const auto saved = theRNG().state;
  setRNGSeed(511);
  grabCut(image, mask, rect, background, foreground, 1, GC_INIT_WITH_RECT);
  theRNG().state = saved;
  f.write("imgproc/segmented", mask);
  f.write("imgproc/backgroundModel", background);
  f.write("imgproc/foregroundModel", foreground);
}

void lenses(Fixtures &f) {
  using namespace cv;
  const Mat input = f.scene(Rect(7, 6, 19, 12)).clone();
  const Mat k = Mat_<double>({3, 3}, {20.5, 0, 9.25, 0, 21.75, 5.5, 0, 0, 1});
  const Mat target = Mat_<double>({3, 3}, {18, 0, 8.5, 0, 19.25, 4.5, 0, 0, 1});
  const Mat coeffs = Mat_<double>({1, 5}, {0.12, -0.05, 0.004, -0.003, 0.006});
  const Mat fisheyeCoeffs = Mat_<double>({4, 1}, {0.03, -0.012, 0.005, -0.0007});
  Mat out, mx, my;
  undistort(input, out, k, coeffs, target);
  f.write("imgproc/undistorted", out);
  initUndistortRectifyMap(k, coeffs, noArray(), target, {17, 10}, CV_32FC1, mx, my);
  f.write("imgproc/mapX", mx);
  f.write("imgproc/mapY", my);
  remap(input, out, mx, my, INTER_LINEAR);
  f.write("imgproc/rectified", out);
  fisheye::undistortImage(input, out, k, fisheyeCoeffs, target, {15, 11});
  f.write("imgproc/fisheyeImage", out);
}

}  // namespace

void regionsAndMaps(Fixtures &f) {
  regionsAndContours(f);
  segmentation(f);
  lenses(f);
}

}  // namespace generated
