#include "Bindings.hpp"
#include "MediaNetworks.hpp"

#include <opencv2/dnn.hpp>
#include <opencv2/features.hpp>
#include <opencv2/flann.hpp>
#include <opencv2/imgcodecs.hpp>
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

  const int shape4[] = {1, 3, 2, 19};
  Mat blob(4, shape4, CV_32F);
  for (size_t i = 0; i < blob.total(); ++i) blob.ptr<float>()[i] = float(i) - 25.5f;
  std::vector<Mat> images;
  dnn::imagesFromBlob(blob, images);
  CV_Assert(images.size() == 1);
  f.write("Generated/layout/widePlane", images.front());

  const char xmp[] = "<x:xmpmeta>sample across two rows</x:xmpmeta>";
  const Mat chunk(std::vector<uchar>(xmp, xmp + sizeof(xmp)), true);
  std::vector<uchar> encoded;
  CV_Assert(imencodeWithMetadata(".png", f.scene(Rect(5, 3, 8, 8)).clone(), {IMAGE_METADATA_XMP},
                                 std::vector<Mat>{chunk.reshape(1, 2)}, encoded));
  f.write("Generated/layout/wideMetadata", Mat(encoded, true));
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

  Mat squares(48, 48, CV_8U);
  for (int i = 0; i < 48 * 48; ++i)
    squares.data[i] = (i / (48 * 8) + i % 48 / 8) % 2 ? 255 : 0;
  Mat guesses = Mat_<Point2f>({2, 1}, {{15, 16}, {32, 31}});
  const bool found = find4QuadCornerSubpix(squares, guesses, {4, 4});
  numbers(f, "layout/refined", {double(found)});
  f.write("Generated/layout/guesses", guesses);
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

void descriptors(Fixtures &f) {
  auto save = [&](const std::string &name, const Ptr<DescriptorMatcher> &matcher, const Mat &a, const Mat &b) {
    std::vector<DMatch> matches;
    matcher->match(a, b, matches);
    std::vector<double> fields;
    for (const auto &m : matches)
      fields.insert(fields.end(), {double(m.queryIdx), double(m.trainIdx), double(m.imgIdx), m.distance});
    numbers(f, "layout/" + name, fields);
  };
  for (bool binary : {false, true}) {
    const std::string name = binary ? "binary" : "float";
    Mat items(3, 19, binary ? CV_8U : CV_32F), query;
    items.row(0).setTo(9);
    items.row(1).setTo(1);
    items.row(2).setTo(4);
    flip(items.rowRange(0, 2), query, 0);
    // Each query differs from its nearest neighbour in the last column.
    query.col(18).setTo(3);
    auto index = ANNIndex::create(19, binary ? ANNIndex::DIST_HAMMING : ANNIndex::DIST_EUCLIDEAN);
    index->addItems(items);
    index->build(2);
    Mat indices, distances;
    index->knnSearch(query, indices, distances, 1);
    f.write("Generated/layout/" + name + "Indices", indices);
    f.write("Generated/layout/" + name + "Distances", distances);
    Mat keys = items, searches = query;
    if (binary) {
      copyMakeBorder(items, keys, 0, 0, 0, 13, BORDER_CONSTANT);
      copyMakeBorder(query, searches, 0, 0, 0, 13, BORDER_CONSTANT);
    }
    const auto metric = binary ? cvflann::FLANN_DIST_HAMMING : cvflann::FLANN_DIST_L2;
    flann::Index linear(keys, flann::LinearIndexParams(), metric);
    linear.knnSearch(searches, indices, distances, 1);
    f.write("Generated/layout/" + name + "LinearIndices", indices);
    f.write("Generated/layout/" + name + "LinearDistances", distances);
    save(name, BFMatcher::create(binary ? NORM_HAMMING : NORM_L2), query, items);
    if (!binary) save("flann", FlannBasedMatcher::create(), query, items);
  }

  // LightGlue reshapes both descriptor matrices to three dimensions. A tiny
  // network uses the maximum of each 19-element row as the index or score.
  using namespace network;
  Bytes graph = message(2, "wide");
  for (auto input : {"kpts0", "kpts1"}) graph += message(11, tensor(input, {1, 3, 2}));
  for (auto input : {"desc0", "desc1"}) graph += message(11, tensor(input, {1, 3, 19}));
  graph += node("Sub", {"kpts0", "kpts1"}, "zero");
  graph += node("ReduceMax", {"desc0"}, "ids", list("axes", {2}) + attribute("keepdims", 1));
  graph += node("Add", {"ids", "zero"}, "pairs");
  graph += node("Flatten", {"pairs"}, "indices", attribute("axis", 2));
  graph += node("Cast", {"indices"}, "matches0", attribute("to", 7));
  graph += node("ReduceMax", {"desc1"}, "mscores0", list("axes", {2}) + attribute("keepdims", 0));
  graph += message(12, tensor("matches0", {3, 2}, 7)) + message(12, tensor("mscores0", {1, 3}));
  auto bytes = model(graph);
  f.write("Generated/layout/network", Mat(bytes, true));
  auto matcher = LightGlueMatcher::create(bytes);
  const Mat points = Mat_<float>({3, 2}, {0, 1, 1, 2, 2, 0});
  matcher->setPairInfo(points, points);
  Mat a = Mat::zeros(3, 19, CV_32F), b = a.clone();
  for (int i = 0; i < 3; ++i) {
    a.at<float>(i, 18) = float(i);
    b.at<float>(i, 18) = 0.75f - i * 0.25f;
  }
  save("lightGlue", matcher, a, b);
}

}  // namespace

void matrixLayouts(Fixtures &f) {
  arithmetic(f);
  coreAndHistograms(f);
  wideRows(f);
  board(f);
  codes(f);
  descriptors(f);
}

}  // namespace generated
