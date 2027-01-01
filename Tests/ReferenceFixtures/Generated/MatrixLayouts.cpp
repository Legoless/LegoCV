#include "Bindings.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

namespace generated {
namespace {

using namespace cv;

void arithmetic(Fixtures &f) {
  Mat image(4, 2, CV_64FC3, Scalar::all(3));
  const Mat column = Mat_<double>({4, 1}, {1, 2, 4, 8});
  std::vector<uchar> bytes;
  // Bitwise operations on Double can yield NaNs. Compare their representations.
  auto run = [&](const Mat &a, const Mat &b) {
    Mat result;
    auto save = [&] {
      CV_Assert(result.isContinuous() && result.size() == image.size() && result.channels() == 3);
      bytes.insert(bytes.end(), result.data, result.data + result.total() * result.elemSize());
    };
    add(a, b, result); save();
    subtract(a, b, result); save();
    multiply(a, b, result); save();
    divide(a, b, result); save();
    absdiff(a, b, result); save();
    compare(a, b, result, CMP_GT); save();
    min(a, b, result); save();
    max(a, b, result); save();
    bitwise_and(a, b, result); save();
    bitwise_or(a, b, result); save();
    bitwise_xor(a, b, result); save();
  };
  run(image, column);
  run(column, image);
  f.write("Generated/layout/arithmetic", Mat(bytes, true));
}

void coreAndHistograms(Fixtures &f) {
  const Mat source = Mat_<int>({2, 1}, {2, 4});
  const Mat shape = Mat_<int>({2, 1}, {2, 3});
  Mat result;
  broadcast(source, shape, result);
  f.write("Generated/layout/broadcast", result);

  const Mat input = Mat_<uchar>({2, 2}, {0, 17, 45, 99});
  Mat colors(256, 1, CV_8UC3);
  for (int i = 0; i < 256; ++i) colors.at<Vec3b>(i) = Vec3b(255 - i, i, 73);
  applyColorMap(input, result, colors);
  f.write("Generated/layout/colors", result);

  const Mat bins = Mat_<float>({8, 1}, {1, 2, 3, 4, 5, 6, 7, 8});
  calcBackProject(std::vector<Mat>{input}, {0}, bins, result, {0, 256}, 1);
  f.write("Generated/layout/backProject", result);
  Mat hist(2, 19, CV_32F);
  for (int i = 0; i < 38; ++i) hist.ptr<float>()[i] = float(i + 1);
  calcBackProject(std::vector<Mat>{input, input}, {0, 1}, hist, result, {0, 128, 0, 128}, 1);
  f.write("Generated/layout/wideHistogram", result);
}

void wideRows(Fixtures &f) {
  const Mat shape = Mat_<int>({3, 1}, {2, 2, 128});
  const Mat indices = Mat_<uchar>({2, 4}, {0, 7, 63, 127, 128, 129, 247, 255});
  for (int depth : {CV_8U, CV_8S, CV_16U, CV_16S, CV_32U, CV_32S, CV_64U, CV_64S,
                    CV_16F, CV_16BF, CV_32F, CV_64F, CV_Bool, CV_8F_E4M3FN, CV_8F_E4M3FNUZ}) {
    Mat table(2, 128, depth), planes, values;
    for (size_t i = 0; i < table.total() * table.elemSize(); ++i)
      table.data[i] = depth == CV_Bool ? uchar(i % 3 == 0) : uchar(i * 37 + i / 128);
    broadcast(table, shape, planes);
    LUT(indices, table, values);
    // Both operations copy entire elements, even for the 8-bit float types.
    std::vector<uchar> bytes(planes.datastart, planes.dataend);
    bytes.insert(bytes.end(), values.datastart, values.dataend);
    f.write("Generated/layout/wide-" + typeToString(depth), Mat(bytes, true));
  }
}

void board(Fixtures &f) {
  const Mat a = Mat_<Point2f>({4, 1}, {{5, 5}, {30, 5}, {30, 30}, {5, 30}});
  const Mat b = Mat_<Point2f>({4, 1}, {{45, 5}, {75, 5}, {75, 30}, {45, 30}});
  const Mat ids = Mat_<int>({2, 1}, {1, 2});
  const std::vector<Mat> corners{a, b};
  const auto dictionary = aruco::getPredefinedDictionary(aruco::DICT_4X4_50);
  aruco::GridBoard grid({2, 2}, 1, 0.3f, dictionary);
  Mat objects, points;
  grid.matchImagePoints(corners, ids, objects, points);
  f.write("Generated/layout/objects", objects);
  f.write("Generated/layout/points", points);

  Mat image = Mat::zeros(64, 128, CV_8UC3);
  drawChessboardCorners(image, {2, 2}, a, true);
  f.write("Generated/layout/chess", image);
  image.setTo(0);
  aruco::drawDetectedMarkers(image, corners, ids);
  f.write("Generated/layout/markers", image);
  image.setTo(0);
  Mat integer;
  a.convertTo(integer, CV_32S);
  aruco::drawDetectedMarkers(image, std::vector<Mat>{integer});
  f.write("Generated/layout/markerCorners", image);
}

void codes(Fixtures &f) {
  const Mat input = Mat::zeros(96, 176, CV_8U);
  const Mat points = Mat_<Point2f>({2, 4}, {{10, 10}, {70, 10}, {70, 70}, {10, 70},
                                           {96, 10}, {156, 10}, {156, 70}, {96, 70}});
  // No code on the blank background. Even here the decoders differ in
  // success flags and the number of empty strings returned for two boxes.
  auto multi = [&](const GraphicalCodeDetector &detector, const std::string &name) {
    std::vector<std::string> labels;
    std::vector<Mat> images;
    const bool ok = detector.decodeMulti(input, points, labels, images);
    for (const auto &label : labels) CV_Assert(label.empty());
    for (const auto &image : images) CV_Assert(image.empty());
    numbers(f, "layout/" + name, {double(ok), double(labels.size()), double(images.size())});
  };
  multi(QRCodeDetector(), "qr");
  barcode::BarcodeDetector detector;
  multi(detector, "barcode");
  Mat straight;
  const auto text = detector.decode(input, points, straight);
  std::vector<std::string> info, types;
  const bool ok = detector.decodeWithType(input, points, info, types);
  for (const auto &label : info) CV_Assert(label.empty());
  for (const auto &type : types) CV_Assert(type.empty());
  numbers(f, "layout/barcodeTypes", {double(text.size()), double(straight.total()),
                                      double(ok), double(info.size()), double(types.size())});
}

}  // namespace

void matrixLayouts(Fixtures &f) {
  arithmetic(f);
  coreAndHistograms(f);
  wideRows(f);
  board(f);
  codes(f);
}

}  // namespace generated
