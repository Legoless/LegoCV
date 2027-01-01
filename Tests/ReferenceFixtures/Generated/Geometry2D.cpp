#include "Bindings.hpp"

#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/geometry/mst.hpp>
#include <opencv2/geometry/segment.hpp>

namespace generated {

static std::vector<double> box(const cv::RotatedRect &r) {
  return {r.center.x, r.center.y, r.size.width, r.size.height, r.angle};
}

static void contours(Fixtures &f) {
  const cv::Mat contour(std::vector<cv::Point>{{1, 2}, {9, 0}, {15, 4}, {8, 6}, {13, 12}, {5, 14}, {0, 9}}, true);
  const cv::Mat other(std::vector<cv::Point>{{4, 3}, {20, 2}, {17, 8}, {6, 11}}, true);
  f.write("Generated/geometry/contour", contour);
  f.write("Generated/geometry/other", other);
  cv::Mat r, hull, indices;
  cv::approxPolyDP(contour, r, 3.8, true);
  f.write("Generated/geometry/douglasPeucker", r);
  cv::approxPolyN(contour, r, 4);
  f.write("Generated/geometry/polygon", r);
  cv::convexHull(contour, hull, true);
  cv::convexHull(contour, indices, false, false);
  f.write("Generated/geometry/hull", hull);
  f.write("Generated/geometry/indices", indices);
  cv::convexityDefects(contour, indices, r);
  f.write("Generated/geometry/defects", r);
  const float overlap = cv::intersectConvexConvex(hull, other, r, false);
  f.write("Generated/geometry/overlap", r);
  const auto bounds = cv::boundingRect(contour);
  numbers(f, "geometry/shape", {double(cv::isContourConvex(contour)), double(cv::isContourConvex(hull)),
                                cv::pointPolygonTest(contour, {6.5f, 4.25f}, true), cv::arcLength(contour, false),
                                cv::contourArea(hull, true), double(bounds.x), double(bounds.y),
                                double(bounds.width), double(bounds.height), overlap,
                                cv::matchShapes(contour, other, cv::CONTOURS_MATCH_I2, 0)});
  const auto m = cv::moments(contour);
  numbers(f, "geometry/moments", {m.m00, m.m10, m.m01, m.m20, m.m11, m.m02, m.m30, m.m21, m.m12, m.m03,
                                   m.mu20, m.mu11, m.mu02, m.mu30, m.mu21, m.mu12, m.mu03,
                                   m.nu20, m.nu11, m.nu02, m.nu30, m.nu21, m.nu12, m.nu03});
  cv::HuMoments(m, r);
  f.write("Generated/geometry/hu", r);

  const cv::RotatedRect rect = cv::minAreaRect(contour);
  numbers(f, "geometry/minBox", box(rect));
  cv::boxPoints(rect, r);
  f.write("Generated/geometry/boxPoints", r);
  cv::Point2f center;
  float radius;
  cv::minEnclosingCircle(contour, center, radius);
  const double triangle = cv::minEnclosingTriangle(contour, r);
  f.write("Generated/geometry/triangle", r);
  cv::Mat points;
  contour.convertTo(points, CV_32F);
  f.write("Generated/geometry/points", points);
  const double polygon = cv::minEnclosingConvexPolygon(points, r, 4);
  f.write("Generated/geometry/enclosing", r);
  const int relation = cv::rotatedRectangleIntersection(rect, {{15, 10}, {12, 7}, -23}, r);
  f.write("Generated/geometry/intersection", r);
  numbers(f, "geometry/enclosures", {center.x, center.y, radius, triangle, polygon, double(relation)});

  numbers(f, "geometry/ellipse", box(cv::fitEllipse(contour)));
  numbers(f, "geometry/ams", box(cv::fitEllipseAMS(contour)));
  numbers(f, "geometry/direct", box(cv::fitEllipseDirect(contour)));
  cv::getClosestEllipsePoints({{7, 8}, {11, 6}, 20}, points, r);
  f.write("Generated/geometry/closest", r);
  cv::fitLine(contour, r, cv::DIST_L2, 0, 0.01, 0.02);
  f.write("Generated/geometry/line", r);
}

static void subdivision(Fixtures &f) {
  const cv::Rect bounds(0, 0, 40, 35);
  const cv::Rect2f fractional(0.5f, 0.25f, 42.f, 37.f);
  const cv::Point2f anchor(3, 5);
  cv::Subdiv2D grid, integer(bounds), floating(fractional);
  grid.initDelaunay(fractional);
  const int initial = grid.insert(anchor);
  grid.initDelaunay(bounds);
  const int id = grid.insert(anchor);
  grid.insert(std::vector<cv::Point2f>{{16, 3}, {28, 10}, {17, 26}, {6, 19}, {13, 11}});
  int edge = 0, vertex = 0, first = 0;
  const int location = grid.locate({12, 8}, edge, vertex);
  cv::Point2f nearest, org, dst;
  const int found = grid.findNearest({14, 12}, &nearest);
  const auto point = grid.getVertex(id, &first);
  const int origin = grid.edgeOrg(edge, &org), target = grid.edgeDst(edge, &dst);
  const std::vector<int> topology{
      initial, integer.insert(anchor), floating.insert(anchor), id, location, edge, vertex, found, first,
      grid.getEdge(edge, cv::Subdiv2D::NEXT_AROUND_LEFT), grid.nextEdge(edge), grid.rotateEdge(edge, 3),
      grid.symEdge(edge), origin, target};
  numbers(f, "geometry/topology", {topology.begin(), topology.end()});
  numbers(f, "geometry/vertices", {nearest.x, nearest.y, point.x, point.y, org.x, org.y, dst.x, dst.y});
  std::vector<cv::Vec4f> edges;
  std::vector<cv::Vec6f> triangles;
  std::vector<int> leading;
  grid.getEdgeList(edges);
  grid.getLeadingEdgeList(leading);
  grid.getTriangleList(triangles);
  f.write("Generated/geometry/edges", cv::Mat(edges, true));
  f.write("Generated/geometry/leading", cv::Mat(leading, true));
  f.write("Generated/geometry/triangles", cv::Mat(triangles, true));
  std::vector<std::vector<cv::Point2f>> facets;
  std::vector<cv::Point2f> centers;
  grid.getVoronoiFacetList({id, found}, facets, centers);
  std::vector<double> values{double(facets.size()), double(centers.size())};
  for (const auto &facet : facets) {
    values.push_back(double(facet.size()));
    for (const auto &p : facet) values.insert(values.end(), {p.x, p.y});
  }
  for (const auto &p : centers) values.insert(values.end(), {p.x, p.y});
  numbers(f, "geometry/facets", values);
}

void geometry2D(Fixtures &f) {
  contours(f);
  subdivision(f);
  cv::Mat rotated = cv::getRotationMatrix2D({7, 11}, 31.5, 1.25), inverse;
  cv::invertAffineTransform(rotated, inverse);
  f.write("Generated/geometry/rotation", rotated);
  f.write("Generated/geometry/inverse", inverse);
  const cv::Mat src = cv::Mat_<float>({4, 2}, {0, 0, 4, 1, 3, 5, 0, 3});
  const cv::Mat dst = cv::Mat_<float>({4, 2}, {2, -1, 7, 2, 5, 9, -1, 3});
  f.write("Generated/geometry/perspective", cv::getPerspectiveTransform(src, dst, cv::DECOMP_SVD));
  f.write("Generated/geometry/affine", cv::getAffineTransform(src.rowRange(0, 3), dst.rowRange(0, 3)));

  const std::vector<cv::MSTEdge> input{{0, 1, 4.5}, {1, 2, -1}, {0, 2, 2}, {2, 3, 7}, {1, 3, 3}, {1, 3, 6}};
  std::vector<cv::MSTEdge> tree;
  const bool connected = cv::buildMST(4, input, tree, cv::MST_PRIM, 2);
  std::vector<double> result{double(connected)};
  for (const auto &e : tree) result.insert(result.end(), {double(e.source), double(e.target), e.weight});
  numbers(f, "geometry/tree", result);
  const cv::Mat cloud = cv::Mat_<float>({5, 3}, {0, 0, 1, 2, 0, 1, 0, 3, 1, 1, 2, 1, 4, 1, 1});
  std::vector<cv::Mat> neighbors;
  for (int i = 0; i < cloud.rows; ++i) {
    neighbors.push_back(cv::Mat_<int>({1, 4}, {i, (i + 1) % 5, (i + 2) % 5, (i + 3) % 5}));
  }
  cv::Mat normals, curvature;
  cv::normalEstimate(normals, curvature, cloud, neighbors);
  f.write("Generated/geometry/normals", normals);
  f.write("Generated/geometry/curvature", curvature);
  numbers(f, "geometry/enums", {double(cv::MatrixType::SPARSE), double(cv::VariableType::SE3),
                                double(cv::MST_KRUSKAL), double(cv::SAC_METHOD_RANSAC), double(cv::SAC_MODEL_SPHERE),
                                double(cv::DIST_HUBER), double(cv::Subdiv2D::NEXT_AROUND_LEFT),
                                double(cv::RANSAC), double(cv::SOLVEPNP_EPNP), double(cv::FM_8POINT),
                                double(cv::USAC_DEFAULT), double(cv::USAC_PARALLEL), double(cv::USAC_FM_8PTS),
                                double(cv::USAC_FAST), double(cv::USAC_ACCURATE), double(cv::USAC_PROSAC),
                                double(cv::USAC_MAGSAC)});
  numbers(f, "geometry/optimization", {double(cv::NONE_POLISHER), double(cv::LSQ_POLISHER),
                                       double(cv::MAGSAC), double(cv::COV_POLISHER),
                                       double(cv::LOCAL_OPTIM_NULL), double(cv::LOCAL_OPTIM_INNER_LO),
                                       double(cv::LOCAL_OPTIM_INNER_AND_ITER_LO), double(cv::LOCAL_OPTIM_GC),
                                       double(cv::SOLVEPNP_MAX_COUNT)});
}

}  // namespace generated
