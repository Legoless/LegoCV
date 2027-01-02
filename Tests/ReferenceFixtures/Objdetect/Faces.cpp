#include "Checks.hpp"
#include "../SyntheticNetworks.hpp"

#include <opencv2/objdetect.hpp>

namespace generated {
namespace {

using namespace network;

std::vector<uchar> detectorModel() {
  // YuNet postprocessing reads four tensors at each stride. The first
  // two boxes overlap. A lower threshold also admits a separate third box.
  Bytes graph = imageGraph("detector", "input", {1, 3, 64, 64});
  for (int stride : {8, 16, 32}) {
    const int side = 64 / stride, n = side * side;
    const int index = stride == 8 ? 27 : stride == 16 ? 5 : 3;
    const auto suffix = "_" + std::to_string(stride);
    std::vector<float> cls(n), obj(n), boxes(4 * n), landmarks(10 * n);
    cls[index] = stride == 8 ? 1.f : stride == 16 ? 0.81f : 0.49f;
    obj[index] = 0.9025f;
    const float x = stride == 8 ? 28 : stride == 16 ? 30 : 48;
    const float y = stride == 8 ? 30 : stride == 16 ? 32 : 46;
    boxes[4 * index] = x / stride - index % side;
    boxes[4 * index + 1] = y / stride - index / side;
    boxes[4 * index + 2] = stride == 8 ? 1.4f : stride == 16 ? 0.7f : -0.75f;
    boxes[4 * index + 3] = boxes[4 * index + 2] + 0.125f;
    const std::vector<cv::Point2f> points{{-7, -6}, {7, -6}, {0, 0}, {-6, 7}, {6, 7}};
    for (int i = 0; i < 5; ++i) {
      landmarks[10 * index + 2 * i] = (x + points[i].x) / stride - index % side;
      landmarks[10 * index + 2 * i + 1] = (y + points[i].y) / stride - index / side;
    }
    graph += prediction("cls" + suffix, {1, n, 1}, cls);
    graph += prediction("obj" + suffix, {1, n, 1}, obj);
    graph += prediction("bbox" + suffix, {1, n, 4}, boxes);
    graph += prediction("kps" + suffix, {1, n, 10}, landmarks);
  }
  return model(graph);
}

std::vector<uchar> recognizerModel() {
  // Four spatial bins per color channel distinguish an image from its reflection.
  Bytes graph = message(2, "recognizer") + message(11, tensor("face", {1, 3, 112, 112}));
  graph += node("AveragePool", {"face"}, "patches", list("kernel_shape", {56, 56}) + list("strides", {56, 56}));
  graph += node("Flatten", {"patches"}, "embedding", attribute("axis", 1));
  graph += message(12, tensor("embedding", {1, 12}));
  return model(graph);
}

void settings(std::vector<double> &values, const cv::Ptr<cv::FaceDetectorYN> &d) {
  const auto size = d->getInputSize();
  values.insert(values.end(), {double(size.width), double(size.height), d->getScoreThreshold(),
                               d->getNMSThreshold(), double(d->getTopK())});
}

}  // namespace

void faces(Fixtures &f) {
  MediaDirectory files;
  const auto yunet = detectorModel(), sface = recognizerModel();
  const auto detection = writeModel(f, files, "detector", yunet);
  const auto recognition = writeModel(f, files, "recognizer", sface);
  const cv::Mat image = f.scene(cv::Rect(0, 0, 61, 60)).clone();
  const auto detector = cv::FaceDetectorYN::create(detection, "", image.size());
  std::vector<double> values;
  settings(values, detector);
  cv::Mat faces;
  values.push_back(detector->detect(image, faces));
  CV_Assert(faces.rows == 1 && faces.cols == 15);
  f.write("faces/one", faces);

  const auto recognizer = cv::FaceRecognizerSF::create(recognition, "");
  cv::Mat aligned, feature, reflected, other;
  recognizer->alignCrop(image, faces, aligned);
  recognizer->feature(aligned, feature);
  f.write("faces/crop", aligned);
  f.write("faces/feature", feature);
  feature = feature.clone();
  cv::flip(aligned, reflected, 1);
  const auto memory = cv::FaceRecognizerSF::create("onnx", sface, {});
  memory->feature(reflected, other);
  f.write("faces/reflected", other);
  const auto cosine = recognizer->match(feature.clone(), other.clone());
  const auto distance = memory->match(feature.clone(), other.clone(), cv::FaceRecognizerSF::FR_NORM_L2);
  numbers(f, "faces/comparisons", {cosine, distance});
  numbers(f, "faces/metrics", {cv::FaceRecognizerSF::FR_COSINE, cv::FaceRecognizerSF::FR_NORM_L2});

  const auto buffered = cv::FaceDetectorYN::create("onnx", yunet, {}, {64, 64}, 0.84f, 0.32f, 12);
  settings(values, buffered);
  buffered->setInputSize(image.size());
  buffered->setScoreThreshold(0.55f);
  buffered->setNMSThreshold(0.4f);
  buffered->setTopK(3);
  settings(values, buffered);
  values.push_back(buffered->detect(image, faces));
  CV_Assert(faces.rows == 2);
  f.write("faces/suppressed", faces);
  buffered->setTopK(1);
  values.push_back(buffered->detect(image, faces));
  f.write("faces/top", faces);
  values.push_back(buffered->detect(cv::Mat(), faces));
  numbers(f, "faces/detector", values);
}

}  // namespace generated
