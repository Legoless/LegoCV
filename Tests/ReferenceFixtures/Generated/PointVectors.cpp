#include "Bindings.hpp"

#include <opencv2/features.hpp>
#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>

namespace generated {
namespace {

template <typename P>
void shapes(Fixtures &f, const std::string &key, const std::vector<P> &points, const std::vector<P> &other) {
  using namespace cv;
  Mat out;
  approxPolyDP(points, out, 3.8, true);
  f.write("geometry/" + key + "DP", out);
  approxPolyN(points, out, 4);
  f.write("geometry/" + key + "N", out);
  convexHull(points, out, true);
  f.write("geometry/" + key + "Hull", out);
  std::vector<P> hull;
  convexHull(points, hull, true);
  const float overlap = intersectConvexConvex(hull, other, out, false);
  f.write("geometry/" + key + "Intersection", out);
  const Rect bounds = boundingRect(points);
  const Moments m = moments(points);
  Point2f center;
  float radius;
  minEnclosingCircle(points, center, radius);
  const std::vector<P> triangle{points[0], points[2], points[5]};
  const double area = minEnclosingTriangle(triangle, out);
  f.write("geometry/" + key + "Triangle", out);
  numbers(f, "points/" + key, {
      contourArea(points, true), arcLength(points, false), double(bounds.x), double(bounds.y),
      double(bounds.width), double(bounds.height), double(isContourConvex(points)), double(isContourConvex(hull)),
      pointPolygonTest(points, {6.5f, 4.25f}, true), matchShapes(points, other, CONTOURS_MATCH_I2, 0), overlap,
      center.x, center.y, radius, area, m.m00, m.m10, m.m01});
  std::vector<double> boxes;
  for (const auto &box : {minAreaRect(points), fitEllipse(points), fitEllipseAMS(points), fitEllipseDirect(points)})
    boxes.insert(boxes.end(), {box.center.x, box.center.y, box.size.width, box.size.height, box.angle});
  numbers(f, "points/" + key + "Boxes", boxes);
  getClosestEllipsePoints({{7, 8}, {11, 6}, 20}, points, out);
  f.write("geometry/" + key + "Closest", out);
  fitLine(points, out, DIST_L2, 0, 0.01, 0.02);
  f.write("geometry/" + key + "Line", out);
  const Mat map = Mat_<double>({2, 3}, {2, -1, 7, 1, 3, -5});
  transform(points, out, map);
  f.write("core/" + key + "Transform", out);
}

}  // namespace

void pointVectors(Fixtures &f) {
  using namespace cv;
  const std::vector<Point> points{{1, 2}, {9, 0}, {15, 4}, {8, 6}, {13, 12}, {5, 14}, {0, 9}};
  const std::vector<Point> other{{4, 3}, {20, 2}, {17, 8}, {6, 11}};
  const std::vector<Point2f> subpixel{{1.25f, 2.5f}, {9, 0}, {15, 4.25f}, {8, 6}, {13, 12}, {5.5f, 14}, {0, 9}};
  const std::vector<Point2f> second{{4.5f, 3}, {20, 2}, {17, 8.5f}, {6, 11}};
  shapes(f, "integer", points, other);
  shapes(f, "float", subpixel, second);
  Mat out, hull;
  const double area = minEnclosingConvexPolygon(subpixel, out, 4);
  f.write("geometry/floatEnclosing", out);
  numbers(f, "points/polygon", {area});
  const std::vector<Point> reversed(points.rbegin(), points.rend());
  numbers(f, "points/reversedArea", {contourArea(reversed), contourArea(reversed, true)});
  convexHull(points, hull);
  f.write("geometry/defaultHull", hull);
  Mat canvas(18, 24, CV_8UC3, Scalar(10, 30, 50));
  fillConvexPoly(canvas, hull, Scalar(61, 93, 29));
  f.write("imgproc/hull", canvas);
  Mat shifted = Mat::zeros(11, 13, CV_8UC3);
  fillConvexPoly(shifted, hull, Scalar(61, 93, 29), LINE_8, 1);
  f.write("imgproc/shiftedHull", shifted);

  const std::vector<std::vector<Point>> nested{
      {{1, 1}, {20, 1}, {20, 14}, {1, 14}},
      {{4, 3}, {17, 3}, {17, 11}, {4, 11}},
      {{7, 5}, {12, 5}, {12, 8}, {7, 8}}};
  const std::vector<Vec4i> hierarchy{{-1, -1, 1, -1}, {-1, -1, 2, 0}, {-1, -1, -1, 1}};
  Mat outlines = Mat::zeros(17, 23, CV_8U);
  drawContours(outlines, nested, 0, Scalar(119), 1, LINE_8, hierarchy, 1, {1, 0});
  f.write("imgproc/firstChild", outlines);
  const Mat perspective = Mat_<double>({3, 3}, {2, -1, 7, 1, 3, -5, 0.125, 0.25, 1});
  perspectiveTransform(subpixel, out, perspective);
  f.write("core/floatPerspective", out);
  const std::vector<Point2d> precise{{2.125, 1.5}, {-1.25, 3.25}, {15, 9.875}};
  perspectiveTransform(precise, out, perspective);
  f.write("core/doublePerspective", out);

  const std::vector<Point> line{{4, 1}, {4, 2}, {4, 3}, {4, 4}, {4, 5}};
  std::vector<Vec3d> lines;
  HoughLinesPointSet(line, lines, 2, 3, 0, 12, 1, 0, CV_PI, CV_PI / 90);
  f.write("imgproc/pointLines", Mat(lines, true));

  Mat corners;
  goodFeaturesToTrack(f.corners, corners, 8, 0.04, 7);
  f.write("imgproc/featureCorners", corners);
  Mat withZone = corners.clone();
  cornerSubPix(f.corners, corners, {4, 3}, {-1, -1}, {TermCriteria::COUNT | TermCriteria::EPS, 19, 0.005});
  f.write("imgproc/refinedCorners", corners);
  cornerSubPix(f.corners, withZone, {4, 3}, {1, 2}, {TermCriteria::COUNT | TermCriteria::EPS, 19, 0.005});
  CV_Assert(norm(corners, withZone, NORM_INF) > 0.01);
  f.write("imgproc/refinedWithZone", withZone);
}

}  // namespace generated
