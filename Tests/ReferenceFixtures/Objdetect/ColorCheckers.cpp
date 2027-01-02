#include "Checks.hpp"
#include "../SyntheticNetworks.hpp"

#include <opencv2/dnn.hpp>
#include <opencv2/objdetect.hpp>

namespace generated {
namespace {

using namespace cv::mcc;

void settings(Fixtures &f, const std::string &name, const DetectorParametersMCC &p) {
  numbers(f, "checker/" + name, {double(p.adaptiveThreshWinSizeMin), double(p.adaptiveThreshWinSizeMax),
          double(p.adaptiveThreshWinSizeStep), p.adaptiveThreshConstant, p.minContoursAreaRate, p.minContoursArea,
          p.confidenceThreshold, p.minContourSolidity, p.findCandidatesApproxPolyDPEpsMultiplier,
          double(p.borderWidth), p.B0factor, p.maxError, double(p.minContourPointsAllowed),
          double(p.minContourLengthAllowed), double(p.minInterContourDistance), double(p.minInterCheckerDistance),
          double(p.minImageSize), double(p.minGroupSize)});
}

void check(Fixtures &f, const std::string &name, const cv::Ptr<CChecker> &checker) {
  CV_Assert(checker);
  const auto center = checker->getCenter();
  std::vector<double> box{double(checker->getTarget()), checker->getCost(), center.x, center.y};
  for (auto point : checker->getBox()) box.insert(box.end(), {point.x, point.y});
  numbers(f, "checker/" + name, box);
  std::vector<double> cells;
  for (auto point : checker->getColorCharts()) cells.insert(cells.end(), {point.x, point.y});
  numbers(f, "checker/" + name + "Cells", cells);
  f.write("checker/" + name + "RGB", checker->getChartsRGB());
  f.write("checker/" + name + "Means", checker->getChartsRGB(false));
  f.write("checker/" + name + "YCbCr", checker->getChartsYCbCr());
}

cv::Mat chart(const cv::Mat &colors) {
  constexpr int step = 52, inset = 5, margin = 26;
  cv::Mat image(4 * step + margin * 2, 6 * step + margin * 2, CV_8UC3, cv::Scalar::all(5));
  for (int i = 0; i < 24; ++i) {
    auto c = colors.at<cv::Vec3i>(i, 0);
    cv::Rect tile(margin + (i % 6) * step + inset, margin + (i / 6) * step + inset,
                  step - 2 * inset, step - 2 * inset);
    image(tile).setTo(cv::Scalar(c[0], c[1], c[2]));
  }
  return image;
}

void manual(Fixtures &f, const cv::Ptr<CCheckerDetector> &detector) {
  auto checker = CChecker::create();
  checker->setTarget(VINYL18);
  checker->setBox({{17.75f, 19.5f}, {143.25f, 18.75f}, {142.125f, 97.75f}, {18.25f, 99.5f}});
  checker->setCenter({80.25f, 58.5f});
  checker->setCost(0.125f);
  cv::Mat rgb(54, 5, CV_64F), ycbcr(54, 5, CV_64F);
  for (int i = 0; i < 270; ++i) {
    rgb.ptr<double>()[i] = 9 + i * 0.5;
    ycbcr.ptr<double>()[i] = 211 - i * 0.25;
  }
  checker->setChartsRGB(rgb);
  checker->setChartsYCbCr(ycbcr);
  check(f, "manual", checker);
  cv::Mat drawing = cv::Mat::zeros(120, 168, CV_8UC3);
  std::vector<cv::Ptr<CChecker>> checkers{checker};
  detector->draw(checkers, drawing, {37, 178, 215}, 1);
  f.write("checker/drawing", drawing);
}

}  // namespace

void colorCheckers(Fixtures &f) {
  auto detector = CCheckerDetector::create();
  manual(f, detector);
  std::vector<double> state{double(detector->getColorChartType()), double(detector->getUseDnnModel()),
                            double(bool(detector->getBestColorChecker()))};
  numbers(f, "checker/charts", {MCC24, SG140, VINYL18});
  detector->setColorChartType(VINYL18);
  state.push_back(detector->getColorChartType());
  f.write("checker/vinyl", detector->getRefColors());
  detector->setColorChartType(MCC24);
  const auto colors = detector->getRefColors();
  f.write("checker/colors", colors);
  const auto image = chart(colors);
  f.write("checker/chart", image);
  DetectorParametersMCC params;
  settings(f, "defaults", params);
  // One threshold window avoids ties between detections from parallel scales.
  params.minImageSize = 140;
  params.adaptiveThreshWinSizeMax = 23;
  params.adaptiveThreshWinSizeStep = 12;
  detector->setDetectionParams(params);
  settings(f, "settings", detector->getDetectionParams());
  state.push_back(detector->process(image, 2));
  state.push_back(double(detector->getListColorChecker().size()));
  check(f, "detected", detector->getBestColorChecker());
  state.push_back(detector->process(image, {cv::Rect(8, 5, 346, 247)}, 1));
  check(f, "region", detector->getListColorChecker().at(0));
  state.push_back(detector->process(cv::Mat::zeros(image.size(), image.type())));
  state.push_back(double(bool(detector->getBestColorChecker())));
  state.push_back(double(detector->getListColorChecker().size()));

  // A low-confidence proposal exercises the neural input and the documented
  // fallback to ordinary color chart detection.
  auto graph = network::imageGraph("checker", "input", {1, image.rows, image.cols, 3});
  graph += network::prediction("detection_boxes:0", {1, 1, 4}, {0, 0, 1, 1});
  graph += network::prediction("detection_scores:0", {1, 1}, {0.25f});
  const auto bytes = network::model(graph);
  f.write("models/checker", cv::Mat(bytes, true));
  const auto net = CCheckerDetector::create(cv::dnn::readNetFromONNX(bytes));
  net->setDetectionParams(params);
  net->setUseDnnModel(true);
  state.push_back(net->getUseDnnModel());
  state.push_back(net->process(image));
  check(f, "fallback", net->getBestColorChecker());
  net->setUseDnnModel(false);
  state.push_back(net->getUseDnnModel());
  numbers(f, "checker/state", state);
}

}  // namespace generated
