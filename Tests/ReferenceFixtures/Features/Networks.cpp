#include "Checks.hpp"
#include "../SyntheticNetworks.hpp"

#include <opencv2/dnn.hpp>
#include <opencv2/features.hpp>

namespace generated {
namespace {

using namespace network;

std::vector<uchar> sparse(bool disk) {
  Bytes graph = imageGraph("sparse", "image", {1, 3, 32, 32});
  // DISK emits batched integer pixel locations. ALIKED emits normalized Float pairs.
  if (disk) {
    graph += prediction("keypoints", {1, 4, 2}, {3, 5, 21, 9, 12, 17, 25, 23}, true);
    graph += prediction("scores", {1, 4, 1}, {0.7f, 0.9f, 0.35f, 0.8f});
  } else {
    graph += prediction("keypoints", {4, 2}, {-0.75f, -0.5f, 0.25f, -0.375f, -0.125f, 0.125f, 0.5f, 0.75f});
    graph += prediction("scores", {4, 1}, {0.3f, 0.8f, 0.75f, 0.625f});
  }
  // Compute four distinct 128-value descriptors from the pixels.
  const std::vector<int> dims = disk ? std::vector<int>{1, 4, 128} : std::vector<int>{4, 128};
  graph += node("ReduceMean", {"image"}, "gray", list("axes", {1}));
  graph += node("AveragePool", {"gray"}, "samples", list("kernel_shape", {1, 2}) + list("strides", {1, 2}));
  graph += shape("layout", dims);
  graph += node("Reshape", {"samples", "layout"}, "descriptors");
  graph += message(12, tensor("descriptors", dims));
  return model(graph);
}

std::vector<uchar> dense() {
  Bytes graph = imageGraph("dense", "image", {1, 1, 32, 32});
  // One high logit per cell. The image controls the confidence ranking and
  // the descriptors sampled at the surviving peaks.
  std::vector<float> logits(64 * 16);
  for (int i = 0; i < 16; ++i) logits[(26 + i % 3) * 16 + i] = 10;
  graph += prediction("output_keypoints", {1, 64, 4, 4}, logits);
  graph += shape("layout", {1, 64, 4, 4});
  graph += node("Reshape", {"image", "layout"}, "output_feats");
  graph += node("AveragePool", {"image"}, "output_heatmap", list("kernel_shape", {8, 8}) + list("strides", {8, 8}));
  graph += message(12, tensor("output_feats", {1, 64, 4, 4}));
  graph += message(12, tensor("output_heatmap", {1, 1, 4, 4}));
  return model(graph);
}

void features(Fixtures &f, const std::string &name, const cv::Ptr<cv::Feature2D> &detector,
              const cv::Mat &mask = cv::Mat()) {
  std::vector<cv::KeyPoint> keys;
  cv::Mat rows;
  detector->detectAndCompute(f.scene, mask, keys, rows);
  CV_Assert(rows.cols == detector->descriptorSize());
  featureRows(f, name, keys, rows, detector->defaultNorm());
}

void settings(std::vector<double> &values, int count, float threshold, cv::Size size) {
  values.insert(values.end(), {double(count), threshold, double(size.width), double(size.height)});
}

}  // namespace

void neuralFeatures(Fixtures &f) {
  MediaDirectory files;
  cv::Mat mask = cv::Mat::zeros(f.scene.size(), CV_8U);
  mask.colRange(0, 40).setTo(255);
  f.write("features/leftMask", mask);
  const auto diskNet = sparse(true);
  const auto diskPath = writeModel(f, files, "disk", diskNet);
  auto disk = cv::DISK::create(diskNet, 3, 0.45f, {48, 32});
  std::vector<double> values;
  settings(values, disk->getMaxKeypoints(), disk->getScoreThreshold(), disk->getImageSize());
  disk->setImageSize({32, 32});
  disk->setMaxKeypoints(2);
  disk->setScoreThreshold(0.25f);
  settings(values, disk->getMaxKeypoints(), disk->getScoreThreshold(), disk->getImageSize());
  features(f, "diskMasked", disk, mask);
  features(f, "diskFile", cv::DISK::create(diskPath, 2, 0.45f, {32, 32}));

  const auto xfeatNet = dense();
  const auto xfeatPath = writeModel(f, files, "xfeat", xfeatNet);
  auto xfeat = cv::XFeat::create(xfeatPath, 7, 0.57f, {64, 32});
  settings(values, xfeat->getMaxKeypoints(), xfeat->getScoreThreshold(), xfeat->getInputSize());
  xfeat->setInputSize({32, 32});
  xfeat->setMaxKeypoints(3);
  xfeat->setScoreThreshold(0.65f);
  settings(values, xfeat->getMaxKeypoints(), xfeat->getScoreThreshold(), xfeat->getInputSize());
  features(f, "xfeatMasked", xfeat, mask);
  features(f, "xfeatBuffer", cv::XFeat::create(xfeatNet, 5, 0.5f, {32, 32}));
  numbers(f, "features/neural", values);

  const auto path = writeModel(f, files, "aliked", sparse(false));
  cv::ALIKED::Params params;
  numbers(f, "features/alikedDefaults", {double(params.inputSize.width), double(params.inputSize.height),
          double(params.normalizeDescriptors), double(params.engine), double(params.backend), double(params.target)});
  params.inputSize = {32, 32};
  params.engine = cv::dnn::ENGINE_OPENCV;
  features(f, "aliked", cv::ALIKED::create(path, params), mask);
  params.normalizeDescriptors = false;
  features(f, "rawAliked", cv::ALIKED::create(path, params));
}

}  // namespace generated
