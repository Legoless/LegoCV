#include "Checks.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

namespace generated {
namespace {

using Encoder = cv::QRCodeEncoder;

cv::Mat enlarge(const cv::Mat &code) {
  cv::Mat image;
  cv::resize(code, image, {}, 6, 6, cv::INTER_NEAREST);
  cv::copyMakeBorder(image, image, 22, 22, 22, 22, cv::BORDER_CONSTANT, cv::Scalar(255));
  return image;
}

cv::Mat curved(const cv::Mat &src) {
  // Compress the vertical scale by up to 13% near the sides. The horizontal
  // module lines now bend, so a four-corner homography cannot straighten them.
  cv::Mat map(src.size(), CV_32FC2), image;
  const float cx = (src.cols - 1) * 0.5f, cy = (src.rows - 1) * 0.5f;
  for (int y = 0; y < src.rows; ++y) {
    for (int x = 0; x < src.cols; ++x) {
      const float u = (x - cx) / cx;
      map.at<cv::Vec2f>(y, x) = {float(x), cy + (y - cy) / (1 - 0.13f * u * u)};
    }
  }
  cv::remap(src, image, map, cv::noArray(), cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(255));
  return image;
}

void aruco(Fixtures &f, const cv::Mat &image) {
  using Detector = cv::QRCodeDetectorAruco;
  Detector defaults;
  Detector::Params params;
  std::vector<double> values;
  auto record = [&](const Detector::Params &p) {
    values.insert(values.end(), {p.minModuleSizeInPyramid, p.maxRotation, p.maxModuleSizeMismatch,
                  p.maxTimingPatternMismatch, p.maxPenalties, p.maxColorsMismatch, p.scaleTimingPatternScore});
  };
  record(defaults.getDetectorParameters());
  params.minModuleSizeInPyramid = 3.5f;
  params.maxRotation = 0.29f;
  params.maxModuleSizeMismatch = 1.65f;
  Detector detector(params);
  record(detector.getDetectorParameters());
  params.maxTimingPatternMismatch = 2.25f;
  params.maxPenalties = 0.42f;
  params.maxColorsMismatch = 0.21f;
  params.scaleTimingPatternScore = 0.88f;
  detector.setDetectorParameters(params);
  record(detector.getDetectorParameters());
  auto finder = detector.getArucoParameters();
  values.push_back(finder.adaptiveThreshConstant);
  finder.adaptiveThreshConstant = 5.25;
  detector.setArucoParameters(finder);
  values.push_back(detector.getArucoParameters().adaptiveThreshConstant);
  numbers(f, "qr/finder", values);
  cv::Mat points, straight;
  const auto content = detector.detectAndDecode(image, points, straight);
  CV_Assert(!content.empty());
  text(f, "qr/aruco", content);
  f.write("qr/arucoPoints", points);
  f.write("qr/arucoStraight", straight);
}

void multiple(Fixtures &f, cv::QRCodeDetector &detector, const cv::Mat &pair) {
  cv::Mat points;
  std::vector<cv::Mat> straight;
  std::vector<std::string> content;
  CV_Assert(detector.detectMulti(pair, points));
  // Detection order can vary between calls. Keep the payload and rectified
  // pixels with their quadrangle when ordering these two codes left to right.
  CV_Assert(points.rows == 2 && points.cols == 4);
  if (points.at<cv::Point2f>(0, 0).x > points.at<cv::Point2f>(1, 0).x) cv::flip(points, points, 0);
  f.write("qr/multiPoints", points);
  CV_Assert(detector.decodeMulti(pair, points, content, straight));
  CV_Assert(content.size() == 2 && straight.size() == 2);
  for (int i = 0; i < 2; ++i) {
    text(f, "qr/item" + std::to_string(i), content[i]);
    f.write("qr/straight" + std::to_string(i), straight[i]);
  }
  content.clear();
  straight.clear();
  CV_Assert(detector.detectAndDecodeMulti(pair, content, points, straight));
  CV_Assert(content.size() == 2 && straight.size() == 2);
  if (points.at<cv::Point2f>(0, 0).x > points.at<cv::Point2f>(1, 0).x) {
    cv::flip(points, points, 0);
    std::swap(content[0], content[1]);
    std::swap(straight[0], straight[1]);
  }
  f.write("qr/combinedPoints", points);
  for (int i = 0; i < 2; ++i) {
    text(f, "qr/combined" + std::to_string(i), content[i]);
    f.write("qr/combinedStraight" + std::to_string(i), straight[i]);
  }
}

}  // namespace

void qrCodes(Fixtures &f) {
  Encoder::Params params;
  numbers(f, "qr/defaults", {double(params.version), double(params.correction_level),
                             double(params.mode), double(params.structure_number)});
  params.version = 2;
  params.correction_level = Encoder::CORRECT_LEVEL_Q;
  params.mode = Encoder::MODE_ECI;
  numbers(f, "qr/enums", {Encoder::MODE_ECI, Encoder::CORRECT_LEVEL_Q, Encoder::ECI_UTF8});
  const auto encoder = Encoder::create(params);
  cv::Mat code, second;
  encoder->encode("Café 23", code);
  encoder->encode("CODE 42", second);
  f.write("qr/code", code);
  f.write("qr/second", second);
  const auto image = enlarge(code);
  cv::QRCodeDetector strict;
  cv::Mat outline;
  const bool normal = strict.detect(image, outline);
  strict.setEpsX(0.001);
  const bool narrow = strict.detect(image, outline);
  CV_Assert(normal && !narrow);
  numbers(f, "qr/epsX", {double(normal), double(narrow)});
  cv::QRCodeDetector detector;
  detector.setEpsX(0.18).setEpsY(0.13).setUseAlignmentMarkers(false);
  cv::Mat points, straight;
  CV_Assert(detector.detect(image, points));
  f.write("qr/points", points);
  const auto first = detector.decode(image, points, straight);
  CV_Assert(first == "Café 23");
  text(f, "qr/text", first);
  f.write("qr/straight", straight);
  numbers(f, "qr/encoding", {double(detector.getEncoding())});
  const auto combined = detector.detectAndDecode(image, points, straight);
  CV_Assert(combined == first);
  f.write("qr/detected", points);
  f.write("qr/decoded", straight);
  cv::Mat pair;
  cv::hconcat(std::vector<cv::Mat>{image, enlarge(second)}, pair);
  multiple(f, detector, pair);
  aruco(f, image);

  const cv::Mat bent = curved(image);
  f.write("qr/bent", bent);
  CV_Assert(detector.detect(bent, points));
  f.write("qr/bentPoints", points);
  const auto decoded = detector.decodeCurved(bent, points, straight);
  CV_Assert(decoded == first);
  f.write("qr/bentStraight", straight);
  const auto both = detector.detectAndDecodeCurved(bent, points, straight);
  CV_Assert(both == first);
  f.write("qr/bentCombined", points);
  f.write("qr/bentDecoded", straight);

  params.mode = Encoder::MODE_STRUCTURED_APPEND;
  params.structure_number = 2;
  std::vector<cv::Mat> pieces;
  Encoder::create(params)->encodeStructuredAppend("FIRST-012345-SECOND-987654", pieces);
  CV_Assert(pieces.size() == 2);
  f.write("qr/firstPart", pieces[0]);
  f.write("qr/lastPart", pieces[1]);

  // A counted, embedded NUL must survive both encoding and raw decoding.
  const std::string payload("a\0b:25", 6);
  Encoder::create()->encode(payload, code);
  f.write("qr/binary", code);
  const auto raw = detector.detectAndDecode(enlarge(code), points, straight);
  CV_Assert(raw == payload);
  text(f, "qr/binary", raw);
  f.write("qr/binaryPoints", points);
  f.write("qr/binaryStraight", straight);

  Encoder::Params explicitMode;
  auto encode = [&](Encoder::EncodeMode mode, const std::string &text, const std::string &name) {
    explicitMode.mode = mode;
    Encoder::create(explicitMode)->encode(text, code);
    CV_Assert(cv::countNonZero(code) < int(code.total()));
    f.write("qr/" + name, code);
  };
  encode(Encoder::MODE_NUMERIC, "0012945", "numeric");
  encode(Encoder::MODE_ALPHANUMERIC, "0AZ $%*+-./:", "alphanumeric");
  encode(Encoder::MODE_BYTE, std::string("A\0B", 3), "byte");
  // OpenCV takes pairs of Shift JIS bytes in Kanji mode.
  encode(Encoder::MODE_KANJI, "\x8a\xbf\x8e\x9a", "kanji");
}

}  // namespace generated
