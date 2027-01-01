#include "Dnn.hpp"
#include "DnnNetworks.hpp"

namespace generated {
namespace {

using namespace cv;
using namespace cv::dnn;

void predict(Fixtures &f, const String &path, const Mat &pixels) {
  const Mat wide = f.scene(Rect(5, 3, 6, 2));
  f.write("dnn/wide", wide);
  Model model(path);
  model.setPreferableBackend(DNN_BACKEND_OPENCV).setPreferableTarget(DNN_TARGET_CPU)
       .enableWinograd(false).enableTF32(false)
       .setInputSize(Size(4, 2)).setInputMean(Scalar(3, 7, 12)).setInputScale(Scalar(0.5, 2, 0.25))
       .setInputCrop(true).setInputSwapRB(true).setOutputNames({"classes", "heat"});
  std::vector<Mat> results;
  model.predict(wide, results);
  CV_Assert(results.size() == 2);
  f.write("dnn/averages", results.at(0));
  f.write("dnn/croppedHeat", results.at(1));

  Model loaded(readNetFromONNX(network::vision()));
  loaded.setInputParams(0.25, {4, 2}, Scalar(3, 9, 1), false, false);
  loaded.predict(pixels, results);
  CV_Assert(results.size() == 2);
  f.write("dnn/heat", results.at(0));
  f.write("dnn/pooled", results.at(1));
}

void classify(Fixtures &f, const String &path, const Mat &pixels) {
  ClassificationModel raw(path);
  raw.setOutputNames({"classes"}).setInputSize(4, 2).setInputScale(Scalar::all(1.0 / 32));
  ClassificationModel soft(readNetFromONNX(network::vision()));
  soft.setEnableSoftmaxPostProcessing(true).setOutputNames({"classes"}).setInputScale(Scalar::all(1.0 / 32));
  int id, normalized;
  float score, probability;
  raw.classify(pixels, id, score);
  soft.classify(pixels, normalized, probability);
  numbers(f, "dnn/classification", {double(raw.getEnableSoftmaxPostProcessing()),
                                     double(soft.getEnableSoftmaxPostProcessing()), double(id), score,
                                     double(normalized)});
  numbers(f, "dnn/softmax", {probability});
}

void dense(Fixtures &f, const String &path, const Mat &pixels) {
  KeypointsModel keypoints(path), strict(readNetFromONNX(network::vision()));
  keypoints.setOutputNames({"heat"}).setInputScale(Scalar::all(1.0 / 32));
  strict.setOutputNames({"heat"}).setInputScale(Scalar::all(1.0 / 32));
  f.write("dnn/keypoints", Mat(keypoints.estimate(pixels), true));
  f.write("dnn/threshold", Mat(strict.estimate(pixels, 0.85f), true));

  SegmentationModel segment(path), swapped(readNetFromONNX(network::vision()));
  segment.setOutputNames({"heat"});
  swapped.setOutputNames({"heat"}).setInputSwapRB(true);
  Mat mask;
  segment.segment(pixels, mask);
  f.write("dnn/segments", mask);
  swapped.segment(pixels, mask);
  f.write("dnn/swappedSegments", mask);
}

void detect(Fixtures &f, const MediaDirectory &directory) {
  const auto bytes = network::detector();
  const auto path = dnnFile(f, directory, "boxes.onnx", bytes);
  DetectionModel model(path), selected(readNetFromONNX(bytes));
  selected.setNmsAcrossClasses(true);
  numbers(f, "dnn/across", {double(model.getNmsAcrossClasses()), double(selected.getNmsAcrossClasses())});
  const Mat frame = Mat::zeros(16, 32, CV_8U);
  std::vector<int> ids;
  std::vector<float> scores;
  std::vector<Rect> boxes;
  model.detect(frame, ids, scores, boxes);
  CV_Assert(boxes.size() == 2);
  f.write("dnn/ids", Mat(ids, true));
  f.write("dnn/confidence", Mat(scores, true));
  f.write("dnn/boxes", Mat(boxes, true));
  selected.detect(frame, ids, scores, boxes, 0.75f, 0.2f);
  CV_Assert(boxes.size() == 1);
  const auto &r = boxes.at(0);
  numbers(f, "dnn/selected", {double(ids.at(0)), scores.at(0), double(r.x), double(r.y),
                               double(r.width), double(r.height)});
}

}  // namespace

void dnnModels(Fixtures &f) {
  const MediaDirectory directory;
  const auto path = dnnFile(f, directory, "vision.onnx", network::vision());
  const cv::Mat pixels = cv::Mat_<cv::Vec3b>({2, 4}, {{11, 21, 6}, {3, 25, 15}, {10, 4, 36}, {19, 3, 7},
                                                     {3, 1, 7}, {20, 32, 1}, {5, 40, 9}, {12, 31, 10}});
  f.write("dnn/pixels", pixels);
  predict(f, path, pixels);
  classify(f, path, pixels);
  dense(f, path, pixels);
  detect(f, directory);
}

}  // namespace generated
