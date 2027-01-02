#include "Checks.hpp"

#include <opencv2/objdetect.hpp>

namespace generated {
namespace {

using namespace cv::aruco;

void settings(Fixtures &f, const std::string &name, const DetectorParameters &p, const RefineParameters &r) {
  numbers(f, "markers/" + name, {double(p.adaptiveThreshWinSizeMin), double(p.adaptiveThreshWinSizeMax),
          double(p.adaptiveThreshWinSizeStep), p.adaptiveThreshConstant, p.minMarkerPerimeterRate, p.maxMarkerPerimeterRate,
          p.polygonalApproxAccuracyRate, p.minCornerDistanceRate, double(p.minDistanceToBorder), p.minMarkerDistanceRate,
          p.minGroupDistance, double(p.cornerRefinementMethod), double(p.cornerRefinementWinSize),
          p.relativeCornerRefinmentWinSize, double(p.cornerRefinementMaxIterations), p.cornerRefinementMinAccuracy,
          double(p.markerBorderBits), double(p.perspectiveRemovePixelPerCell), p.perspectiveRemoveIgnoredMarginPerCell,
          p.maxErroneousBitsInBorderRate, p.minOtsuStdDev, p.errorCorrectionRate, p.aprilTagQuadDecimate, p.aprilTagQuadSigma,
          double(p.aprilTagMinClusterPixels), double(p.aprilTagMaxNmaxima), p.aprilTagCriticalRad, p.aprilTagMaxLineFitMse,
          double(p.aprilTagMinWhiteBlackDiff), double(p.aprilTagDeglitch), double(p.detectInvertedMarker),
          double(p.useAruco3Detection), double(p.minSideLengthCanonicalImg), p.minMarkerLengthRatioOriginalImg,
          p.validBitIdThreshold, r.minRepDistance, r.errorCorrectionRate, double(r.checkAllOrders)});
}

void dictionary(Fixtures &f, const Dictionary &original) {
  Dictionary base(original.bytesList.rowRange(3, 5), 5, 2);
  auto extended = extendDictionary(6, 5, base, 217);
  f.write("markers/base", base.bytesList);
  f.write("markers/extended", extended.bytesList);
  cv::Mat marker;
  extended.generateImageMarker(4, 72, marker, 2);
  f.write("markers/generated", marker);
  auto bits = Dictionary::getBitsFromByteList(extended.bytesList.row(4), 5, 3);
  auto ratio = extended.getMarkerBits(4, 2);
  f.write("markers/bits", bits);
  f.write("markers/bytes", Dictionary::getByteListFromBits(bits));
  f.write("markers/ratio", ratio);
  int id = -1, rotation = -1;
  bool found = extended.identify(bits, id, rotation, 0.75);
  CV_Assert(found && id == 4);
  std::vector<double> values{double(base.markerSize), double(base.maxCorrectionBits), double(extended.markerSize),
                             double(extended.maxCorrectionBits), double(found), double(id), double(rotation),
                             double(extended.getDistanceToId(bits, 4)), double(extended.getDistanceToId(bits, 4, false))};
  ratio.at<float>(0, 0) = 0.5f;
  found = extended.identify(ratio, id, rotation, 1, 0.6f);
  CV_Assert(found && id == 4);
  values.insert(values.end(), {double(found), double(id), double(rotation),
                double(extended.getDistanceToId(ratio, 4, true, 0.6f)),
                double(extended.getDistanceToId(ratio, 1, false, 0.42f))});
  numbers(f, "markers/identity", values);

  DetectorParameters params;
  RefineParameters refine;
  settings(f, "defaults", params, refine);
  params.adaptiveThreshWinSizeMin = 5;
  params.adaptiveThreshWinSizeMax = 31;
  params.adaptiveThreshWinSizeStep = 6;
  params.minDistanceToBorder = 7;
  params.minGroupDistance = 0.25f;
  params.cornerRefinementMethod = CORNER_REFINE_SUBPIX;
  params.cornerRefinementWinSize = 9;
  params.cornerRefinementMaxIterations = 25;
  params.aprilTagMinClusterPixels = 8;
  params.errorCorrectionRate = 0.75;
  params.detectInvertedMarker = true;
  refine = RefineParameters(6.5f, 1.75f, false);
  ArucoDetector detector(extended);
  detector.setDetectorParameters(params);
  detector.setRefineParameters(refine);
  settings(f, "custom", detector.getDetectorParameters(), detector.getRefineParameters());

  cv::FileStorage fs("markers.yml", cv::FileStorage::WRITE | cv::FileStorage::MEMORY);
  extended.writeDictionary(fs, "dictionary");
  std::vector<double> status{double(params.writeDetectorParameters(fs, "parameters")),
                             double(refine.writeRefineParameters(fs, "refinement"))};
  detector.write(fs, "detector");
  const auto yaml = fs.releaseAndGetString();
  text(f, "markers/archive", yaml);
  cv::FileStorage input(yaml, cv::FileStorage::READ | cv::FileStorage::MEMORY);
  Dictionary copy;
  DetectorParameters restored;
  RefineParameters recovered;
  status.push_back(copy.readDictionary(input["dictionary"]));
  status.push_back(restored.readDetectorParameters(input["parameters"]));
  status.push_back(recovered.readRefineParameters(input["refinement"]));
  f.write("markers/restored", copy.bytesList);
  settings(f, "restored", restored, recovered);
  numbers(f, "markers/archiveStatus", status);

  CharucoBoard board({4, 3}, 2, 1.25f, original);
  CharucoDetector chess(board);
  CharucoParameters options;
  std::vector<double> controls{double(options.minMarkers), double(options.tryRefineMarkers), double(options.checkMarkers)};
  options.minMarkers = 1;
  options.tryRefineMarkers = true;
  options.checkMarkers = false;
  options.cameraMatrix = cv::Mat_<double>({3, 3}, {370, 0, 151, 0, 392, 98, 0, 0, 1});
  options.distCoeffs = cv::Mat_<double>({1, 4}, {0.003, -0.07, 0.002, 0.001});
  chess.setCharucoParameters(options);
  chess.setDetectorParameters(params);
  chess.setRefineParameters(refine);
  const auto &stored = chess.getCharucoParameters();
  controls.insert(controls.end(), {double(stored.minMarkers), double(stored.tryRefineMarkers), double(stored.checkMarkers)});
  numbers(f, "markers/options", controls);
  f.write("markers/intrinsics", stored.cameraMatrix);
  f.write("markers/distortion", stored.distCoeffs);
  settings(f, "chess", chess.getDetectorParameters(), chess.getRefineParameters());
}

void tags(Fixtures &f, const Dictionary &four, const Dictionary &five, const Dictionary &april) {
  cv::Mat image(155, 429, CV_8U, cv::Scalar(255)), a, b, c;
  generateImageMarker(four, 4, 90, a);
  five.generateImageMarker(16, 98, b);
  generateImageMarker(april, 22, 120, c);
  f.write("markers/four", a);
  f.write("markers/five", b);
  f.write("markers/april", c);
  a.copyTo(image(cv::Rect(25, 34, 90, 90)));
  b.copyTo(image(cv::Rect(160, 20, 98, 98)));
  c.copyTo(image(cv::Rect(290, 15, 120, 120)));
  f.write("markers/sheet", image);

  std::vector<cv::Mat> corners, rejected;
  cv::Mat ids, sources;
  ArucoDetector multi(std::vector<Dictionary>{four, five});
  multi.setDictionaries({five, april, four});
  for (const auto &dict : multi.getDictionaries()) {
    f.write("markers/bytes" + std::to_string(dict.markerSize), dict.bytesList);
  }
  multi.detectMarkersMultiDict(image, corners, ids, rejected, sources);
  CV_Assert(ids.total() == 3 && sources.total() == 3);
  f.write("markers/ids", ids);
  f.write("markers/sources", sources);
  coordinates(f, "mixed", corners);
  coordinates(f, "mixedRejected", rejected);

  DetectorParameters params;
  params.cornerRefinementMethod = CORNER_REFINE_APRILTAG;
  ArucoDetector tag(four, params);
  tag.setDictionary(april);
  f.write("markers/tagDictionary", tag.getDictionary().bytesList);
  tag.detectMarkers(image, corners, ids, rejected);
  CV_Assert(ids.total() == 1 && ids.at<int>(0) == 22);
  f.write("markers/tagId", ids);
  coordinates(f, "tagCorners", corners);
  coordinates(f, "tagRejected", rejected);
  numbers(f, "markers/enums", {DICT_APRILTAG_36h11, CORNER_REFINE_APRILTAG});
}

}  // namespace

void markers(Fixtures &f) {
  const auto four = getPredefinedDictionary(DICT_4X4_50), five = getPredefinedDictionary(DICT_5X5_50);
  dictionary(f, five);
  tags(f, four, five, getPredefinedDictionary(DICT_APRILTAG_36h11));
}

}  // namespace generated
