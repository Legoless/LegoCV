#include "Dnn.hpp"
#include "DnnNetworks.hpp"
#include "../DnnTFLite.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <opencv2/dnn/utils/inference_engine.hpp>

namespace generated {
namespace {

using namespace cv;
using namespace cv::dnn;

// Wall times change on every run. Compare the rows and call counts in a
// stable order, and check the time conversion against each run's own ticks.
void profile(Fixtures &f, Net &net, const String &name) {
  std::vector<double> timings;
  const int64 total = net.getPerfProfile(timings);
  CV_Assert(total > 0 && total == int64(std::accumulate(timings.begin(), timings.end(), 0.)));
  std::vector<String> names, ms, counts;
  net.getPerfProfile(names, ms, counts);
  CV_Assert(!names.empty() && names.size() == ms.size() && names.size() == counts.size());
  std::vector<String> rows;
  for (size_t i = 0; i < names.size(); ++i) {
    CV_Assert(std::stod(ms[i]) >= 0);
    rows.push_back(names[i] + "/" + counts[i]);
  }
  std::sort(rows.begin(), rows.end());
  String report = std::to_string(timings.size());
  for (const auto &row : rows) report += "\n" + row;
  text(f, "dnn/" + name, report);
}

void branches(Fixtures &f, const MediaDirectory &directory, const Mat &a, const Mat &b) {
  const auto bytes = network::branches();
  const auto path = dnnFile(f, directory, "branches.onnx", bytes);
  Net net = readNetFromONNX(path);
  const auto defaultTrace = net.getTracingMode();
  const auto defaultProfile = net.getProfilingMode();
  net.setTracingMode(DNN_TRACE_OP);
  net.setProfilingMode(DNN_PROFILE_DETAILED);
  numbers(f, "dnn/modes", {double(net.getModelFormat()), double(defaultTrace), double(defaultProfile),
                           double(net.getTracingMode()), double(net.getProfilingMode())});
  net.setTracingMode(DNN_TRACE_NONE);
  net.setInputShape("right", MatShape({1, 6}));
  net.finalizeNet();
  net.setInput(b, "right");
  net.setInput(a, "left");
  f.write("dnn/first", net.forward());
  profile(f, net, "detailed");
  // Tick positions follow graph order, while report rows follow execution time.
  String layers;
  for (const auto &name : net.getLayerNames()) {
    const auto layer = net.getLayer(net.getLayerId(name));
    layers += layer->name + "/" + layer->type + "\n";
  }
  text(f, "dnn/profileLayers", layers);
  net.printPerfProfile();
  f.write("dnn/intermediate", net.forward("delta"));

  std::vector<MatShape> inputs, outputs;
  net.getLayerShapes({MatShape({1, 6}), MatShape({1, 6})}, {CV_32F, CV_32F}, 0, inputs, outputs);
  std::vector<double> shapes;
  for (const auto &list : {inputs, outputs}) {
    shapes.push_back(double(list.size()));
    for (const auto &s : list) {
      shapes.insert(shapes.end(), {double(s.layout), double(s.C), double(s.dims)});
      for (int d : s) shapes.push_back(d);
    }
  }
  numbers(f, "dnn/shapes", shapes);

  std::vector<Mat> selected, single, all;
  net.forward(selected, std::vector<String>{"short", "reverse", "long", "short"});
  net.forward(single, "long");
  std::vector<std::vector<Mat>> groups;
  net.forward(groups, std::vector<String>{"short", "reverse", "delta"});
  net.setProfilingMode(DNN_PROFILE_SUMMARY);
  net.forward(all);
  profile(f, net, "summary");
  CV_Assert(all.size() == 3 && selected.size() == 4 && single.size() == 1 && groups.size() == 3);
  CV_Assert(groups[0].size() == 2 && groups[1].size() == 1 && groups[2].size() == 1);
  CV_Assert(norm(selected[0], all[2]) == 0 && norm(selected[1], all[0]) == 0 && norm(selected[2], all[1]) == 0);
  CV_Assert(norm(selected[3], selected[0]) == 0 && norm(single[0], all[1]) == 0);
  CV_Assert(norm(groups[0][0], all[2]) == 0 && norm(groups[0][1], all[1]) == 0);
  CV_Assert(norm(groups[1][0], all[0]) == 0 && norm(groups[2][0], net.forward("delta")) == 0);
  for (size_t i = 0; i < all.size(); ++i) f.write("dnn/output" + std::to_string(i), all[i]);

  auto check = [&](Net other) {
    other.setInput(a, "left");
    other.setInput(b, "right");
    CV_Assert(norm(other.forward(), all[0]) == 0);
  };
  check(readNet(path));
  check(readNetFromONNX(bytes, ENGINE_OPENCV));
  check(readNet("onnx", bytes));

  // Change both inputs to make accidental reuse of the previous result visible.
  net.setInput(b, "left");
  net.setInput(a, "right");
  f.write("dnn/swapped", net.forward());
}

void formats(Fixtures &f, const MediaDirectory &directory, const Mat &a) {
  const std::vector<uchar> lite(std::begin(network::relu), std::end(network::relu));
  const auto path = dnnFile(f, directory, "relu.tflite", lite);
  Net fromFile = readNetFromTFLite(path, ENGINE_OPENCV);
  fromFile.setInput(a, "values");
  const auto positive = fromFile.forward();
  f.write("dnn/positive", positive);
  for (auto net : {readNet(path), readNetFromTFLite(lite), readNet("tflite", lite)}) {
    net.setInput(a);
    CV_Assert(norm(net.forward(), positive) == 0);
  }
  const auto bytes = network::floats("matrix", {2, 3}, {1, -3, 0.25f, 4, 17, -9});
  const auto tensor = dnnFile(f, directory, "tensor.pb", {bytes.begin(), bytes.end()});
  f.write("dnn/tensor", readTensorFromONNX(tensor));

  const float bias[] = {99, 2, -3, 5, 7, 11, -1, 101};
  const auto *raw = reinterpret_cast<const uchar *>(bias);
  dnnFile(f, directory, "bias.bin", {raw, raw + sizeof(bias)});
  const auto file = dnnFile(f, directory, "external.onnx", network::external());
  auto mapped = readNetFromONNX(file, ENGINE_OPENCV, true);
  mapped.setInput(a, "values");
  f.write("dnn/shifted", mapped.forward());

  const auto quantized = network::quantized();
  f.write("dnn/quantized.onnx", Mat(quantized, true));
  Net net = readNetFromONNX(quantized);
  net.setInput(a, "samples");
  std::vector<Mat> q;
  net.forward(q, std::vector<String>{"reconstructed", "codes"});
  CV_Assert(q.size() == 2 && q[1].type() == CV_8U);
  f.write("dnn/codes", q[1]);
  f.write("dnn/reconstructed", q[0]);
  numbers(f, "dnn/formats", {double(fromFile.getModelFormat()), double(net.getModelFormat())});
}

void attention(Fixtures &f) {
  const auto model = network::attention();
  f.write("dnn/attention.onnx", Mat(model, true));
  auto net = readNetFromONNX(model);
  net.enableKVCache();
  net.reserveKVCache(8);
  const Mat query = Mat_<float>({1, 1, 1, 4}, {1, -2, 0, 1});
  const Mat k1 = Mat_<float>({1, 1, 1, 4}, {1, 1, 0, 1}), k2 = Mat_<float>({1, 1, 1, 4}, {0, -1, 1, 0});
  const Mat v1 = Mat_<float>({1, 1, 1, 4}, {1, 2, -3, 4}), v2 = Mat_<float>({1, 1, 1, 4}, {5, -1, 3, 7});
  auto token = [&](const Mat &key, const Mat &value) {
    net.setInput(query, "query");
    net.setInput(key, "key");
    net.setInput(value, "value");
    return net.forward();
  };
  f.write("dnn/prefill", token(k1, v1));
  f.write("dnn/weighted", token(k2, v2));
  net.resetKVCache();
  f.write("dnn/reset", token(k2, v2));
  net.disableKVCache();
  CV_Assert(norm(token(k1, v1), v1) == 0 && norm(token(k2, v2), v2) == 0);
}

void cache(Fixtures &f) {
  const auto model = network::cache();
  f.write("dnn/cache.onnx", Mat(model, true));
  auto net = readNetFromONNX(model);
  const Mat first = Mat_<float>({1, 3}, {1, -3, 5}), second = Mat_<float>({1, 3}, {-2, 4, 7});
  net.enableKVCache();
  net.setInput(first, "step");
  f.write("dnn/cacheFirst", net.forward());
  net.setInput(second, "step");
  f.write("dnn/cacheNext", net.forward());
  net.resetKVCache();
  net.setInput(second, "step");
  f.write("dnn/cacheReset", net.forward());
  net.disableKVCache();
  net.setInput(first, "step");
  net.setInput(second, "past_key_values.0");
  f.write("dnn/cacheExplicit", net.forward());
}

void inputViews(Fixtures &f) {
  using namespace network;
  // A digit at the start of an actual tensor name does not make it an index.
  Bytes graph = message(2, "half") + message(11, tensor("2x", {2, 3}, 10));
  graph += node("Relu", {"2x"}, "y") + message(12, tensor("y", {2, 3}, 10));
  const auto bytes = model(graph);
  f.write("dnn/half.onnx", Mat(bytes, true));
  auto net = readNetFromONNX(bytes);
  const Mat values = Mat_<float>({2, 5}, {99, 0.5f, 0.75f, 1, 77, 88, 1.75f, 2, 2.25f, 66});
  Mat parent;
  values.convertTo(parent, CV_16F);
  f.write("dnn/halfInput", parent);
  const auto half = parent(Rect(1, 0, 3, 2)).clone();
  net.setInput(half, "2x");
  const auto result = net.forward();
  f.write("dnn/halfResult", result);
  // OpenCV also accepts the FP16 bit patterns in a packed UInt16 matrix.
  net.setInput(Mat(2, 3, CV_16U, half.data), "0");
  const auto fromBits = net.forward();
  CV_Assert(fromBits.type() == result.type() && fromBits.shape() == result.shape());
  CV_Assert(std::memcmp(fromBits.data, result.data, result.total() * result.elemSize()) == 0);
}

void rejectedModels(Fixtures &f, const MediaDirectory &directory) {
  using namespace network;
  const auto graph = message(2, "invalid") + message(11, tensor("x", {2, 3})) + message(12, tensor("y", {2, 3}));
  auto rejected = [&](const String &name, const Bytes &op) {
    const auto bytes = model(graph + op);
    const auto file = dnnFile(f, directory, name, bytes);
    // 5.1.0 logs the import failure and hands an empty network to the caller.
    CV_Assert(readNetFromONNX(file).empty() && readNetFromONNX(file, ENGINE_OPENCV, true).empty());
    CV_Assert(readNetFromONNX(bytes).empty() && readNet(file).empty() && readNet("onnx", bytes).empty());
  };
  rejected("unknown.onnx", node("UnknownOperation", {"x"}, "y"));
  rejected("missingInput.onnx", node("Add", {"x", "absent"}, "y"));

  auto invalidLite = [&](const String &name, const std::vector<uchar> &bytes) {
    const auto file = dnnFile(f, directory, name + ".tflite", bytes);
    numbers(f, "dnn/" + name, {
        dnnError([&] { readNetFromTFLite(file); }),
        dnnError([&] { readNetFromTFLite(bytes); }),
        dnnError([&] { readNet(file); }),
        dnnError([&] { readNet("tflite", bytes); }),
    });
  };
  invalidLite("unsupportedLite", {std::begin(unsupportedLite), std::end(unsupportedLite)});
  invalidLite("missingLite", {std::begin(missingLite), std::end(missingLite)});
}

void errors(Fixtures &f, const MediaDirectory &directory, const Mat &input) {
  const std::vector<uchar> damaged{8, 8, 7, 9, 10, 1, 1};
  const auto missing = directory.file("missing.onnx");
  auto net = readNetFromONNX(network::branches());
  const auto opName = net.getLayerNames().back();
  std::vector<Mat> outputs;
  numbers(f, "dnn/errors", {
      dnnError([&] { readNetFromONNX(missing); }),
      dnnError([&] { readNetFromONNX(damaged); }),
      dnnError([&] { readNetFromTFLite(damaged); }),
      dnnError([&] { net.getLayer("missing"); }),
      dnnError([&] { net.forward("missing"); }),
      dnnError([&] { net.forward(outputs, opName); }),
      dnnError([&] { net.setInput(input, "missing"); }),
      dnnError([&] { net.forwardAsync(); }),
      dnnError([&] { net.reserveKVCache(64); }),
      dnnError([&] { net.forward(); }),
  });
  const auto xml = directory.file("model.xml"), bin = directory.file("model.bin");
  const std::vector<uchar> config{'<', 'x', '/', '>'};
  numbers(f, "dnn/openvino", {
      dnnError([&] { readNetFromModelOptimizer(xml, bin); }),
      dnnError([&] { readNetFromModelOptimizer(config, damaged); }),
      dnnError([&] { Net::readFromModelOptimizer(xml, bin); }),
      dnnError([&] { Net::readFromModelOptimizer(config, damaged); }),
      // Builds without plugin loading take net_openvino.cpp's direct error path.
      double(Error::StsError),
  });
  numbers(f, "dnn/unavailable", {
      dnnError([&] { getInferenceEngineBackendType(); }),
      dnnError([&] { setInferenceEngineBackendType("NGRAPH"); }),
      dnnError([&] { getInferenceEngineVPUType(); }),
      dnnError([&] { getInferenceEngineCPUType(); }),
  });
  resetMyriadDevice();
  releaseHDDLPlugin();
  auto targets = getAvailableTargets(DNN_BACKEND_OPENCV);
  CV_Assert(!targets.empty() && targets.front() == DNN_TARGET_CPU);
  numbers(f, "dnn/targets", {double(targets.front()), double(DNN_TARGET_CPU_FP16)});
}

}  // namespace

void dnnGraphs(Fixtures &f) {
  const MediaDirectory directory;
  const cv::Mat a = cv::Mat_<float>({1, 6}, {-10, 1.3125f, 5.25f, -1, 65, 21});
  const cv::Mat b = cv::Mat_<float>({1, 6}, {9, 2, 7, -4, -1, 15});
  f.write("dnn/left", a);
  f.write("dnn/right", b);
  branches(f, directory, a, b);
  formats(f, directory, a);
  attention(f);
  cache(f);
  inputViews(f);
  rejectedModels(f, directory);
  errors(f, directory, a);
}

}  // namespace generated
