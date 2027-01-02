#include "Bindings.hpp"

#include <opencv2/core/async.hpp>
#include <opencv2/core/bindings_utils.hpp>
#include <opencv2/core/optim.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgproc/bindings.hpp>

namespace generated {

void numbers(Fixtures &f, const std::string &name, const std::vector<double> &values) {
  cv::Mat row(1, static_cast<int>(values.size()), CV_64F);
  std::copy(values.begin(), values.end(), row.ptr<double>());
  f.write("Generated/" + name, row);
}

void text(Fixtures &f, const std::string &name, const std::string &value) {
  f.write("Generated/" + name, cv::Mat(std::vector<uchar>(value.begin(), value.end()), true));
}

static void core(Fixtures &f) {
  cv::Mat a = cv::Mat_<double>({2, 2}, {4, 1, 2, 3});
  cv::Mat b = cv::Mat_<double>({2, 2}, {1, 3, 0, 5});
  cv::Mat r, s, t;
  cv::gemm(a, b, 2, a, -1, r, cv::GEMM_1_T);
  f.write("Generated/gemm", r);
  cv::sort(a, r, cv::SORT_EVERY_COLUMN | cv::SORT_DESCENDING);
  f.write("Generated/sort", r);
  cv::dft(a, r, cv::DFT_COMPLEX_OUTPUT);
  f.write("Generated/dft", r);
  const bool solved = cv::solve(a, b, r, cv::DECOMP_LU);
  f.write("Generated/solve", r);
  cv::SVDecomp(a, r, s, t, cv::SVD::FULL_UV);
  f.write("Generated/svd", r);
  cv::calcCovarMatrix(a, r, s, cv::COVAR_NORMAL | cv::COVAR_ROWS | cv::COVAR_SCALE);
  f.write("Generated/covariance", r);
  f.write("Generated/average", s);
  const auto objective = cv::Mat_<double>({1, 2}, {2, 3});
  const auto constraints = cv::Mat_<double>({3, 3}, {1, 0, 4, 0, 1, 3, 1, 1, 5});
  const int status = cv::solveLP(objective, constraints, r);
  f.write("Generated/lp", r);
  std::vector<int> assignment;
  const double cost = cv::linearAssignment(a, assignment);
  double lo, hi;
  cv::Point minPos, maxPos;
  cv::minMaxLoc(a, &lo, &hi, &minPos, &maxPos);
  std::vector<double> mean, deviation;
  cv::meanStdDev(a, mean, deviation);
  numbers(f, "math", {double(solved), double(status), cost, double(assignment.at(0)), double(assignment.at(1)),
                      lo, hi, double(minPos.x), double(minPos.y), double(maxPos.x), double(maxPos.y),
                      cv::norm(a, b, cv::NORM_L1), cv::sum(a)[0], mean.at(0), deviation.at(0), cv::cubeRoot(27.f)});
  cv::compare(a, cv::Scalar(2), r, cv::CMP_GE);
  f.write("Generated/compare", r);
  cv::add(a, cv::Scalar(1.5), r, cv::noArray(), CV_32F);
  f.write("Generated/add", r);
  cv::transpose(a, std::vector<int>{1, 0}, r);
  f.write("Generated/transpose", r);
  cv::reduce(a, r, cv::ReduceParams(cv::REDUCE_SUM, {1}, true, CV_64F));
  f.write("Generated/reduce", r);
  cv::Mat x = cv::Mat_<float>({3, 2}, {0, 0, 3, 4, 6, 8});
  cv::batchDistance(x, x, r, CV_32F, cv::noArray());
  f.write("Generated/distances", r);
  cv::batchDistance(x, x, r, CV_32F, s, cv::NORM_L2, 1);
  f.write("Generated/indices", s);
  cv::Mat labels;
  const double compactness = cv::kmeans(x, 1, labels, cv::TermCriteria(cv::TermCriteria::COUNT, 5, 0),
                                         1, cv::KMEANS_PP_CENTERS, r);
  numbers(f, "cluster", {compactness, r.at<float>(0, 0), r.at<float>(0, 1)});
  cv::MatShape shape({1, 3, 2, 4});
  shape.layout = cv::DATA_LAYOUT_NCHW;
  const auto converted = shape.toLayout(cv::DATA_LAYOUT_NHWC);
  const auto flat = shape.flatten(1, 2);
  const auto expanded = shape.squeeze({0}).unsqueeze({0});
  auto erased = expanded;
  erased.erase(erased.begin() + 1);
  numbers(f, "shape", {double(converted[1]), double(converted[2]), double(converted[3]), double(converted.layout),
                       double(flat[1]), double(expanded[1]), double(shape.hasSymbols()),
                       double(erased.dims), double(erased[1])});
  text(f, "version", cv::getVersionString());
}

static void values(Fixtures &f) {
  cv::RotatedRect box({5, 6}, {4, 2}, 30);
  const auto bounds = box.boundingRect();
  const auto exact = box.boundingRect2f();
  std::vector<cv::Point2f> corners;
  box.points(corners);
  const auto area = cv::rectangleIntersectionArea({0, 0, 6, 3}, {2, 1, 7, 5});
  cv::Point start(-3, 5), end(21, 5);
  const bool clipped = cv::clipLine({0, 0, 12, 12}, start, end);
  numbers(f, "box", {double(bounds.x), double(bounds.y), double(bounds.width), double(bounds.height),
                     exact.x, exact.y, exact.width, exact.height, corners.at(0).x, corners.at(0).y, area,
                     double(clipped), double(start.x), double(start.y), double(end.x), double(end.y)});
  const cv::KeyPoint first(2, 3, 6, 45, 0.75f, 4, 9), second(3, 4, 6);
  std::vector<cv::Point2f> points;
  std::vector<cv::KeyPoint> keys;
  cv::KeyPoint::convert({first, second}, points, {1, 0});
  cv::KeyPoint::convert(points, keys, 2, 3, 4, 5);
  const cv::DMatch match(3, 4, 5, 0.25f);
  numbers(f, "keys", {first.pt.x, first.pt.y, first.size, first.angle, first.response, double(first.octave),
                      double(first.class_id), cv::KeyPoint::overlap(first, second), points[0].x, points[1].y,
                      keys[0].pt.x, keys[1].size, keys[0].response, double(keys[1].octave), double(keys[0].class_id),
                      double(match.queryIdx), double(match.trainIdx), double(match.imgIdx), match.distance});
  cv::Mat channels(3, 4, CV_8UC3, cv::Scalar(10, 23, 45));
  std::vector<cv::Mat> separated;
  cv::split(channels, separated);
  std::vector<cv::Mat> copied{separated[1].clone(), separated[0].clone()};
  cv::mixChannels(std::vector<cv::Mat>{channels}, copied, std::vector<int>{1, 1, 2, 0});
  cv::Mat merged;
  cv::merge(copied, merged);
  f.write("Generated/merged", merged);
  cv::Mat image(12, 12, CV_8U, cv::Scalar());
  cv::ellipse(image, box, cv::Scalar(255), 1, cv::LINE_8);
  cv::drawMarker(image, {3, 4}, cv::Scalar(45), cv::MARKER_DIAMOND, 4);
  f.write("Generated/markers", image);
}

static void algorithms(Fixtures &f) {
  auto clahe = cv::createCLAHE(2.5, {4, 4});
  cv::Mat out;
  clahe->apply(f.corners, out);
  f.write("Generated/clahe", out(cv::Rect(5, 3, 16, 16)));
  auto ballard = cv::createGeneralizedHoughBallard();
  auto guil = cv::createGeneralizedHoughGuil();
  ballard->setCannyLowThresh(42);
  guil->setLevels(21);
  const auto detector = cv::createLineSegmentDetector(cv::LSD_REFINE_NONE);
  cv::Mat canvas(24, 24, CV_8UC3, cv::Scalar());
  const std::vector<cv::Vec4f> lines{{2, 3, 17, 3}, {2, 9, 17, 9}};
  detector->drawSegments(canvas, lines);
  f.write("Generated/segments", canvas);
  const std::vector<cv::Vec4f> first{lines.front()};
  const int difference = detector->compareSegments({24, 24}, lines, first);
  detector->compareSegments({24, 24}, lines, first, canvas);
  f.write("Generated/segmentDifference", canvas);
  const auto size = clahe->getTilesGridSize();
  cv::TickMeter timer;
  cv::AsyncArray async;
  const auto level = cv::utils::logging::getLogLevel();
  const auto previous = cv::utils::logging::setLogLevel(level);
  numbers(f, "objects", {clahe->getClipLimit(), double(size.width), double(size.height),
                         double(ballard->getCannyLowThresh()), double(guil->getLevels()), double(difference),
                         double(timer.getCounter()), double(async.valid()), double(previous == level),
                         double(cv::getDefaultAlgorithmHint())});
  text(f, "algorithm", clahe->getDefaultName());
  cv::FileStorage writer("sample.yml", cv::FileStorage::WRITE | cv::FileStorage::MEMORY);
  writer.startWriteStruct("pair", cv::FileNode::MAP);
  writer.write("names", std::vector<std::string>{"blue", "red"});
  writer.write("count", int64_t(5000000000));
  writer.endWriteStruct();
  clahe->write(writer, "model");
  const auto yaml = writer.releaseAndGetString();
  cv::FileStorage reader(yaml, cv::FileStorage::READ | cv::FileStorage::MEMORY);
  const auto pair = reader["pair"];
  clahe->read(reader["model"]);
  numbers(f, "storage", {double(reader.getFormat()), double(pair.type()), double(pair.size()),
                         pair["count"].real(), double(pair["names"].isSeq())});
  text(f, "first", pair["names"][0].string());
  text(f, "keysText", pair.keys()[0] + "," + pair.keys()[1]);
  int baseline = 0;
  const auto legacy = cv::getTextSize("hello", cv::FONT_HERSHEY_SIMPLEX, 1, 2, &baseline);
  cv::FontFace face;
  const auto rect = cv::getTextSize({64, 64}, "Swift", {8, 24}, face, 12, 0, cv::PUT_TEXT_ALIGN_LEFT, cv::Range());
  numbers(f, "text", {double(legacy.width), double(legacy.height), double(baseline),
                      double(rect.x), double(rect.y), double(rect.width), double(rect.height)});
}

}  // namespace generated

void bindings(Fixtures &f) {
  generated::core(f);
  generated::values(f);
  generated::algorithms(f);
  generated::bindingImages(f);
  generated::storage(f);
  generated::pointVectors(f);
  generated::outputFlags(f);
  generated::arithmetic(f);
  generated::tensors(f);
  generated::linearAlgebra(f);
  generated::spectra(f);
  generated::runtime(f);
  generated::coreValues(f);
  generated::imageFilters(f);
  generated::imageStatistics(f);
  generated::regionsAndMaps(f);
  generated::drawings(f);
  generated::detectors(f);
  generated::conversions(f);
  generated::stereo(f);
  generated::geometry2D(f);
  generated::geometryEstimation(f);
  generated::geometryEpipolar(f);
  generated::calibration(f);
  generated::pointCloud(f);
  generated::pointFiles(f);
  generated::pointDepth(f);
  generated::pointVolume(f);
  generated::pointSlam(f);
  generated::geometryPose(f);
  generated::modules(f);
  generated::rules(f);
}
