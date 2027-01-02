#include "Bindings.hpp"

#include <opencv2/dnn.hpp>
#include <opencv2/features.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/stitching/detail/autocalib.hpp>
#include <opencv2/stitching/detail/camera.hpp>
#include <opencv2/stitching/detail/matchers.hpp>
#include <opencv2/stitching/detail/util.hpp>
#include <opencv2/stitching/warpers.hpp>

namespace generated {

/// Two small ONNX graphs, written as protobuf fields without external model files.
static std::vector<uchar> networkModel(bool textScores = false) {
  using Bytes = std::string;
  const auto number = [](int field, int value) { return Bytes{char(field << 3), char(value)}; };
  const auto bytes = [](int field, const Bytes &value) {
    return Bytes{char(field << 3 | 2), char(value.size())} + value;
  };
  const auto tensor = [&](const Bytes &name, std::vector<int> dims, const std::vector<float> &values) {
    Bytes result;
    for (int dim : dims) result += number(1, dim);
    const Bytes raw(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    return result + number(2, 1) + bytes(8, name) + bytes(9, raw);
  };
  const auto value = [&](const Bytes &name, std::vector<int> dims) {
    Bytes shape;
    for (int dim : dims) shape += bytes(1, number(1, dim));
    return bytes(1, name) + bytes(2, bytes(1, number(1, 1) + bytes(2, shape)));
  };
  if (textScores) {
    // Reshape three pixels into one time step of CTC scores (blank, a, b).
    const Bytes shape = number(1, 3) + number(2, 7) + number(7, 1) + number(7, 1) + number(7, 3) + bytes(8, "s");
    const Bytes node = bytes(1, "x") + bytes(1, "s") + bytes(2, "y") + bytes(4, "Reshape");
    const Bytes graph = bytes(1, node) + bytes(2, "graph") + bytes(5, shape) +
                        bytes(11, value("x", {1, 1, 1, 3})) + bytes(12, value("y", {1, 1, 3}));
    const Bytes model = number(1, 8) + bytes(7, graph) + bytes(8, number(2, 13));
    return {model.begin(), model.end()};
  }
  // Multiply a row of three floats by a 3 x 2 matrix and add a row.
  const Bytes node = bytes(1, "x") + bytes(1, "weights") + bytes(1, "bias") + bytes(2, "y") + bytes(3, "gemm") +
                     bytes(4, "Gemm");
  const Bytes graph = bytes(1, node) + bytes(2, "graph") + bytes(5, tensor("weights", {3, 2}, {1, 2, 3, 4, 5, 6})) +
                      bytes(5, tensor("bias", {1, 2}, {10, 20})) + bytes(11, value("x", {1, 3})) + bytes(12, value("y", {1, 2}));
  const Bytes model = number(1, 8) + Bytes{7 << 3 | 2, char(graph.size() | 0x80), char(graph.size() >> 7)} + graph +
                      bytes(8, number(2, 13));
  return {model.begin(), model.end()};
}

/// Declarations that hdr_parser drops or that depend on another module being built.
static void recovered(Fixtures &f) {
  cv::Mat source, r;
  cv::cvtColor(f.scene(cv::Rect(5, 3, 16, 16)), source, cv::COLOR_BGR2GRAY);
  const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_CROSS, {3, 3});
  cv::Filter2DParams params;
  params.ddepth = CV_32F;
  params.borderType = cv::BORDER_CONSTANT;
  cv::filter2D(source, r, kernel, params);
  f.write("Generated/filterBorder", r);

  const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
  const cv::aruco::CharucoBoard board({3, 4}, 1, 0.5f, dictionary);
  std::vector<double> nearest;
  for (const auto &lists : {board.getNearestMarkerIdx(), board.getNearestMarkerCorners()})
    for (const auto &list : lists) nearest.insert(nearest.end(), list.begin(), list.end());
  numbers(f, "nearestMarkers", nearest);

  const cv::Mat training = cv::Mat_<float>({4, 2}, {0, 0, 3, 4, 9, 9, -5, 2}), query = cv::Mat_<float>({1, 2}, {3, 5});
  std::vector<cv::DMatch> matches;
  cv::FlannBasedMatcher().match(query, training, matches);
  numbers(f, "flannMatch", {double(matches.at(0).trainIdx), matches.at(0).distance});
}

/// Results in non-const references that OpenCV's headers do not mark as outputs.
static void unmarkedOutputs(Fixtures &f) {
  std::vector<float> tilts, rolls;
  cv::AffineFeature::create(cv::ORB::create(), 2, 0)->getViewParams(tilts, rolls);
  std::vector<double> params(tilts.begin(), tilts.end());
  params.insert(params.end(), rolls.begin(), rolls.end());
  numbers(f, "affineViews", params);

  for (const double sign : {1.0, -1.0}) {
    const cv::Mat homography = cv::Mat_<double>({3, 3}, {0.9, -0.1 * sign, 20, 0.2, 1.1, -35, 1e-4, 2e-4, 1});
    double f0 = 0, f1 = 0;
    bool f0Ok = false, f1Ok = false;
    cv::detail::focalsFromHomography(homography, f0, f1, f0Ok, f1Ok);
    numbers(f, sign > 0 ? "focals" : "focalsMirrored", {f0, f1, double(f0Ok), double(f1Ok)});
  }

  cv::Rect roi;
  const bool overlap = cv::detail::overlapRoi({3, 4}, {10, -2}, {20, 30}, {40, 25}, roi);
  numbers(f, "overlapRoi", {double(overlap), double(roi.x), double(roi.y), double(roi.width), double(roi.height)});
}

/// Writes what `call` leaves in a destination that had content, and in `fresh`. That one starts as
/// zeros if OpenCV would leave its elements uninitialised.
template <class Call> static void kept(Fixtures &f, const std::string &name, cv::Mat destination, cv::Mat fresh, Call call) {
  call(destination);
  call(fresh);
  f.write("Generated/kept/" + name, destination);
  f.write("Generated/fresh/" + name, fresh);
}

/// Functions that leave elements of their output unchanged.
static void keptContent(Fixtures &f) {
  cv::Mat source, other;
  cv::cvtColor(f.scene(cv::Rect(5, 3, 16, 16)), source, cv::COLOR_BGR2GRAY);
  cv::rotate(source, other, cv::ROTATE_180);
  const cv::Mat mask = source > 120, filled(16, 16, CV_8U, cv::Scalar(77));
  auto copy = [&] { return filled.clone(); };
  auto zeros = [&] { return cv::Mat(cv::Mat::zeros(16, 16, CV_8U)); };
  kept(f, "copyTo", copy(), zeros(), [&](cv::Mat &d) { cv::copyTo(source, d, mask); });
  kept(f, "add", copy(), zeros(), [&](cv::Mat &d) { cv::add(source, other, d, mask); });
  kept(f, "subtract", copy(), zeros(), [&](cv::Mat &d) { cv::subtract(source, other, d, mask); });
  kept(f, "bitwiseAnd", copy(), zeros(), [&](cv::Mat &d) { cv::bitwise_and(source, other, d, mask); });
  kept(f, "bitwiseOr", copy(), zeros(), [&](cv::Mat &d) { cv::bitwise_or(source, other, d, mask); });
  kept(f, "bitwiseXor", copy(), zeros(), [&](cv::Mat &d) { cv::bitwise_xor(source, other, d, mask); });
  kept(f, "bitwiseNot", copy(), zeros(), [&](cv::Mat &d) { cv::bitwise_not(source, d, mask); });
  kept(f, "normalize", copy(), zeros(), [&](cv::Mat &d) { cv::normalize(source, d, 10, 200, cv::NORM_MINMAX, -1, mask); });

  // Moves the image by whole pixels, so that no CPU rounds differently.
  const cv::Mat affine = cv::Mat_<double>({2, 3}, {1, 0, 4, 0, 1, -3});
  const cv::Mat perspective = cv::Mat_<double>({3, 3}, {1, 0, 4, 0, 1, -3, 0, 0, 1});
  cv::Mat maps[] = {cv::Mat(16, 16, CV_32F), cv::Mat(16, 16, CV_32F)};
  for (int y = 0; y < 16; ++y)
    for (int x = 0; x < 16; ++x) maps[0].at<float>(y, x) = x - 4, maps[1].at<float>(y, x) = y + 3;
  const auto nearest = cv::INTER_NEAREST;
  const auto border = cv::BORDER_TRANSPARENT;
  kept(f, "warpAffine", copy(), zeros(), [&](cv::Mat &d) { cv::warpAffine(source, d, affine, {16, 16}, nearest, border); });
  kept(f, "warpPerspective", copy(), zeros(),
       [&](cv::Mat &d) { cv::warpPerspective(source, d, perspective, {16, 16}, nearest, border); });
  kept(f, "remap", copy(), zeros(), [&](cv::Mat &d) { cv::remap(source, d, maps[0], maps[1], nearest, border); });
  kept(f, "warpPolar", copy(), zeros(), [&](cv::Mat &d) { cv::warpPolar(source, d, {16, 16}, {8, 8}, 20, nearest); });
  const cv::Mat camera = cv::Mat_<float>({3, 3}, {20, 0, 8, 0, 20, 8, 0, 0, 1});
  const float angle = 0.3f;
  const cv::Mat rotation =
      cv::Mat_<float>({3, 3}, {std::cos(angle), -std::sin(angle), 0, std::sin(angle), std::cos(angle), 0, 0, 0, 1});
  cv::PyRotationWarper warper("plane", 20);
  const cv::Size size = warper.warpRoi(source.size(), camera, rotation).size();
  kept(f, "rotationWarper", cv::Mat(size, CV_8U, cv::Scalar(77)), cv::Mat::zeros(size, CV_8U),
       [&](cv::Mat &d) { warper.warp(source, camera, rotation, nearest, border, d); });
  kept(f, "rotationWarperBackward", copy(), zeros(), [&](cv::Mat &d) {
    cv::Mat warped;
    warper.warp(source, camera, rotation, nearest, cv::BORDER_CONSTANT, warped);
    warper.warpBackward(warped, camera, rotation, nearest, border, {16, 16}, d);
  });

  const std::vector<cv::Mat> images{source};
  kept(f, "histogram", cv::Mat(8, 1, CV_32F, cv::Scalar(100)), cv::Mat(),
       [&](cv::Mat &d) { cv::calcHist(images, {0}, cv::Mat(), d, {8}, {0, 256}, true); });

  const cv::Mat query = cv::Mat_<float>({2, 2}, {0, 0, 5, 5}), train = cv::Mat_<float>({2, 2}, {1, 0, 9, 9});
  for (const bool filled : {true, false}) {
    cv::Mat distances = filled ? cv::Mat(cv::Mat_<float>({2, 2}, {0.5f, 3, 1, 2})) : cv::Mat::zeros(2, 2, CV_32F);
    cv::Mat indices = filled ? cv::Mat(cv::Mat_<int>({2, 2}, {3, 4, 5, 6})) : cv::Mat::zeros(2, 2, CV_32S);
    cv::batchDistance(query, train, distances, CV_32F, indices, cv::NORM_L2, 2, cv::noArray(), 10);
    const std::string folder = filled ? "Generated/kept/" : "Generated/fresh/";
    f.write(folder + "distances", distances);
    f.write(folder + "indices", indices);
  }
}

/// What C++ puts in the fields of a new struct when the header does not say so.
static void structDefaults(Fixtures &f) {
  const cv::detail::CameraParams camera;
  const cv::detail::MatchesInfo matches;
  const cv::Moments moments;
  numbers(f, "structDefaults",
          {camera.focal, camera.aspect, camera.ppx, camera.ppy, double(matches.src_img_idx),
           double(matches.dst_img_idx), double(matches.num_inliers), matches.confidence, moments.m00, moments.nu03});
}

/// Codes that C++ declares as int and Swift as an enum.
static void codes(Fixtures &f) {
  cv::Mat source, r;
  cv::cvtColor(f.scene(cv::Rect(5, 3, 16, 16)), source, cv::COLOR_BGR2GRAY);
  cv::warpPolar(source, r, {16, 16}, {8, 8}, 20, cv::INTER_NEAREST | cv::WARP_POLAR_LOG | cv::WARP_INVERSE_MAP);
  f.write("Generated/warpPolarLog", r);
  cv::demosaicing(source, r, cv::COLOR_BayerGB2BGR);
  f.write("Generated/demosaicing", r);

  const std::vector<uchar> model = networkModel();
  f.write("Generated/network", cv::Mat(model, true).t());
  cv::dnn::Net net = cv::dnn::readNetFromONNX(model);
  const std::vector<cv::MatShape> shapes{cv::MatShape({1, 3})};
  numbers(f, "networkCost", {double(net.getFLOPS(shapes, {CV_32F}))});
  net.setInput(cv::Mat_<float>({1, 3}, {1, 2, 3}));
  f.write("Generated/networkOutput", net.forward());

  const auto scores = networkModel(true);
  f.write("Generated/textNetwork", cv::Mat(scores, true).t());
  cv::dnn::TextRecognitionModel recognition(cv::dnn::readNetFromONNX(scores));
  recognition.setInputParams(1, {3, 1});
  recognition.setDecodeType("CTC-prefix-beam-search").setDecodeOptsCTCPrefixBeamSearch(10, 3);
  recognition.setVocabulary({"a", "b"});
  const cv::Mat pixels = cv::Mat_<uchar>({1, 3}, {0, 10, 1});
  text(f, "recognized", recognition.recognize(pixels));
}

void rules(Fixtures &f) {
  codes(f);
  structDefaults(f);
  recovered(f);
  keptContent(f);
  unmarkedOutputs(f);

  std::vector<cv::KeyPoint> provided{{96, 80, 31, 0, 0, 0, 7}, {5, 5, 31, 0, 0, 0, 8}, {140, 100, 31, 0, 0, 0, 9}};
  cv::Mat descriptors;
  cv::ORB::create()->detectAndCompute(f.corners, cv::noArray(), provided, descriptors, true);
  std::vector<double> ids;
  for (const auto &point : provided) ids.push_back(point.class_id);
  numbers(f, "providedKeypointIds", ids);
  f.write("Generated/providedDescriptors", descriptors);

  // The equivalent positive angles for detectors that supply -1 or wrap past a full turn.
  std::vector<cv::KeyPoint> oriented{{70, 70, 12, 359}, {90, 80, 10, 90}};
  cv::SIFT::create()->compute(f.corners, oriented, descriptors);
  f.write("Generated/siftAngles", descriptors);
  const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
  const cv::Mat ratios = dictionary.getMarkerBits(49);
  cv::Mat bits;
  ratios.convertTo(bits, CV_8U);
  numbers(f, "markerCellDistances", {double(dictionary.getDistanceToId(bits, 49)),
                                     double(dictionary.getDistanceToId(ratios, 49, true, 0.5f))});

  cv::Mat random(2, 2, CV_64SC3);
  cv::setRNGSeed(12345);
  cv::randu(random, cv::Scalar(0), cv::Scalar(100, 100, 100));
  f.write("Generated/randu", random);
  cv::randu(random, cv::Scalar(0), cv::Scalar(64));
  f.write("Generated/randuPowerOfTwo", random);
}

}  // namespace generated
