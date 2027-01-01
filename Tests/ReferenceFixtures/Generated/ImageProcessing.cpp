#include "../Fixtures.hpp"

#include <opencv2/geometry/2d.hpp>
#include <opencv2/imgproc.hpp>

namespace {

void numbers(Fixtures &f, const std::string &name, const std::vector<double> &values) {
  cv::Mat row(1, static_cast<int>(values.size()), CV_64F);
  std::copy(values.begin(), values.end(), row.ptr<double>());
  f.write("Generated/" + name, row);
}

void filters(Fixtures &f) {
  cv::Mat source = f.corners(cv::Rect(5, 3, 16, 16)).clone(), r;
  cv::Mat gray = f.scene(cv::Rect(5, 3, 16, 16)).clone();
  cv::cvtColor(gray, source, cv::COLOR_BGR2GRAY);
  f.write("Generated/input", source);
  cv::rotate(source, r, cv::ROTATE_90_CLOCKWISE);
  f.write("Generated/rotate", r);
  cv::Mat kernel = cv::getStructuringElement(cv::MORPH_CROSS, {3, 3});
  f.write("Generated/kernel", kernel);
  cv::erode(source, r, kernel);
  f.write("Generated/erode", r);
  cv::morphologyEx(source, r, cv::MORPH_GRADIENT, kernel, {-1, -1}, 1, cv::BORDER_CONSTANT, cv::Scalar(23));
  f.write("Generated/morphology", r);
  cv::Filter2DParams params;
  params.ddepth = CV_32F;
  params.borderType = cv::BORDER_REPLICATE;
  cv::filter2D(source, r, kernel, params);
  f.write("Generated/filter", r);
  cv::Mat gaussian = cv::getGaussianKernel(5, 1.5, CV_64F);
  f.write("Generated/gaussian", gaussian);
  const double level = cv::threshold(source, r, 45, 255, cv::THRESH_BINARY);
  f.write("Generated/binary", r);
  cv::adaptiveThreshold(source, r, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY_INV, 3, 1);
  f.write("Generated/adaptive", r);
  cv::applyColorMap(source, r, cv::COLORMAP_JET);
  f.write("Generated/map", r);
  cv::Mat bg(2, 2, CV_8UC3, cv::Scalar(125, 19, 42)), fg(2, 2, CV_8UC4, cv::Scalar(12, 24, 36, 100));
  cv::alphaComposite(fg, bg, r, cv::ALPHA_COMPOSITE_OVER);
  f.write("Generated/alpha", r);
  cv::Mat x = cv::Mat_<float>({2, 2}, {0, 0.5f, 1.25f, 2});
  cv::Mat y = cv::Mat_<float>({2, 2}, {0, 1, 2.5f, 3});
  cv::Mat indices;
  cv::convertMaps(x, y, r, indices, CV_16SC2);
  f.write("Generated/map1", r);
  f.write("Generated/map2", indices);
  cv::Mat hist;
  cv::calcHist(std::vector<cv::Mat>{source}, {0}, cv::Mat(), hist, {8}, {0.f, 256.f});
  f.write("Generated/hist", hist);
  cv::calcBackProject(std::vector<cv::Mat>{source}, {0}, hist, r, {0.f, 256.f}, 1);
  f.write("Generated/backProjection", r);
  cv::matchTemplate(source, source(cv::Rect(2, 3, 4, 5)), r, cv::TM_SQDIFF);
  double minScore;
  cv::Point match;
  cv::minMaxLoc(r, &minScore, nullptr, &match);
  cv::Mat floating;
  source.convertTo(floating, CV_64F);
  double response = 0;
  cv::Point2d shift = cv::phaseCorrelate(floating, floating, cv::noArray(), &response);
  numbers(f, "scores", {level, cv::compareHist(hist, hist, cv::HISTCMP_INTERSECT),
                        double(match.x), double(match.y), shift.x, shift.y, response});
}

void contours(Fixtures &f) {
  cv::Mat image(16, 16, CV_8U, cv::Scalar());
  std::vector<std::vector<cv::Point>> polygons{{{2, 2}, {8, 2}, {8, 8}, {2, 8}}, {{10, 10}, {14, 10}, {10, 14}}};
  cv::fillPoly(image, polygons, cv::Scalar(255));
  f.write("Generated/polygons", image);
  std::vector<std::vector<cv::Point>> found;
  std::vector<cv::Vec4i> hierarchy;
  cv::findContours(image, found, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
  std::vector<double> points;
  for (size_t i = 0; i < found.size(); ++i) {
    points.push_back(double(found[i].size()));
    for (auto p : found[i]) { points.push_back(p.x); points.push_back(p.y); }
    for (int k = 0; k < 4; ++k) points.push_back(hierarchy[i][k]);
  }
  numbers(f, "contours", points);
  cv::Mat outlines(16, 16, CV_8U, cv::Scalar());
  cv::drawContours(outlines, found, -1, cv::Scalar(100), 1, cv::LINE_8, hierarchy);
  f.write("Generated/outlines", outlines);
  cv::Mat labels, distances;
  const int count = cv::connectedComponents(image, labels, 8, CV_32S, cv::CCL_WU);
  f.write("Generated/labels", labels);
  cv::distanceTransform(image, distances, labels, cv::DIST_L1, cv::DIST_MASK_3, cv::DIST_LABEL_CCOMP);
  f.write("Generated/distance", distances);
  f.write("Generated/distanceLabels", labels);
  cv::Mat mask;
  cv::Rect rect;
  const int changed = cv::floodFill(image, mask, {3, 3}, cv::Scalar(44), &rect, {}, {}, cv::FLOODFILL_FIXED_RANGE);
  f.write("Generated/fill", image);
  numbers(f, "components", {double(count), double(changed), double(rect.x), double(rect.y),
                            double(rect.width), double(rect.height)});
  cv::Mat model1, model2, segmentation;
  cv::grabCut(f.scene, segmentation, {20, 10, 18, 19}, model1, model2, 0, cv::GC_INIT_WITH_RECT);
  f.write("Generated/grab", segmentation(cv::Rect(18, 8, 24, 24)));
}

void vectors(Fixtures &f) {
  cv::Mat image(32, 32, CV_8U, cv::Scalar());
  cv::line(image, {5, 1}, {5, 30}, cv::Scalar(255));
  std::vector<cv::Vec2f> lines;
  std::vector<cv::Vec3f> votes;
  cv::HoughLines(image, lines, 1, CV_PI / 180, 24);
  cv::HoughLines(image, votes, 1, CV_PI / 180, 24);
  std::vector<cv::Point2f> points{{4, 1}, {4, 2}, {4, 3}, {4, 4}, {4, 5}};
  std::vector<cv::Vec3d> sets;
  cv::HoughLinesPointSet(points, sets, 2, 3, 0, 12, 1, 0, CV_PI, CV_PI / 90);
  numbers(f, "hough", {double(lines.size()), lines.at(0)[0], lines.at(0)[1],
                        double(votes.size()), votes.at(0)[0], votes.at(0)[1], votes.at(0)[2],
                        double(sets.size()), sets.at(0)[0], sets.at(0)[1], sets.at(0)[2]});
  cv::Mat empty(32, 32, CV_8U, cv::Scalar());
  std::vector<cv::Vec3f> circles;
  std::vector<cv::Vec4f> scored;
  cv::HoughCircles(empty, circles, cv::HOUGH_GRADIENT, 1, 4);
  cv::HoughCircles(empty, scored, cv::HOUGH_GRADIENT, 1, 4);
  cv::Mat a = cv::Mat_<float>({2, 2}, {0.5f, 0, 0.5f, 4});
  cv::Mat b = cv::Mat_<float>({2, 2}, {0.5f, 2, 0.5f, 5});
  float bound = 10;
  cv::Mat flow;
  float distance = cv::EMD(a, b, cv::DIST_L1, cv::noArray(), &bound, flow);
  f.write("Generated/flow", flow);
  numbers(f, "vectors", {double(circles.size()), double(scored.size()), distance, bound, double(cv::DIST_L1)});
}

}  // namespace

void bindingImages(Fixtures &f) {
  filters(f);
  contours(f);
  vectors(f);
}
