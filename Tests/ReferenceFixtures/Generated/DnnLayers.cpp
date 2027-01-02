#include "Dnn.hpp"

#include <opencv2/dnn/all_layers.hpp>

namespace generated {

void dnnLayers(Fixtures &f) {
  using namespace cv;
  using namespace cv::dnn;

  numbers(f, "dnn/enums", {
      double(AUTO_PAD_SAME_LOWER), double(Reduce2Layer::ReduceType::LOG_SUM_EXP), double(ACTIV_GELU_APPROX),
      double(NaryEltwiseLayer::OPERATION::BITWISE_XOR), double(LOSS_REDUCTION_SUM),
      double(DNN_BACKEND_OPENCV), double(DNN_TARGET_CPU_FP16), double(DNN_TRACE_OP),
      double(DNN_PROFILE_DETAILED), double(DNN_MODEL_TFLITE), double(DNN_ARG_TEMP),
      double(ENGINE_ORT), double(DNN_PMODE_LETTERBOX), double(SoftNMSMethod::SOFTNMS_GAUSSIAN),
  });

  const DictValue axis(1), slope(0.25), name("gain");
  std::vector<double> kinds;
  for (const auto &value : {axis, slope, name}) {
    kinds.insert(kinds.end(), {double(value.isInt()), double(value.isReal()), double(value.isString())});
  }
  kinds.push_back(axis.getIntValue());
  kinds.push_back(slope.getRealValue(0));
  numbers(f, "dnn/values", kinds);
  text(f, "dnn/name", name.getStringValue());

  // Dropping the string selects max pooling, and a unit stride changes the shape.
  Net pool;
  LayerParams window;
  window.set("pool", DictValue("ave"));
  window.set("kernel_size", DictValue(2));
  window.set("stride", DictValue(2));
  pool.addLayerToPrev("mean", "Pooling", CV_32F, window);
  pool.setInput(Mat_<float>({1, 1, 2, 4}, {1, 2, 3, 4, 5, 6, 7, 8}));
  f.write("dnn/meanPool", pool.forward());

  Net affine;
  LayerParams coefficients;
  coefficients.set("axis", DictValue(2));
  coefficients.set("bias_term", DictValue(1));
  coefficients.blobs = {Mat_<float>({1, 3}, {2, -3, 4}), Mat_<float>({1, 3}, {10, 20, -30})};
  affine.addLayerToPrev("affine", "Scale", CV_32F, coefficients);
  affine.setInput(Mat_<float>({1, 2, 3, 1}, {1, 2, 3, 4, 5, 6}));
  f.write("dnn/affine", affine.forward());

  Net net;
  const bool empty = net.empty();
  net.setInputsNames({"values"});
  LayerParams activation, scale;
  activation.set("negative_slope", slope);
  const int relu = net.addLayer("leaky", "ReLU", CV_32F, activation);
  net.connect("", "leaky");
  scale.set("axis", axis);
  scale.blobs = {Mat_<float>({1, 3}, {2, 4, 0.5f})};
  f.write("dnn/gain", scale.blobs.at(0));
  const int gain = net.addLayerToPrev("gain", "Scale", CV_32F, scale);
  const int output = net.registerOutput("result", gain, 0);
  net.setInputShape("values", MatShape({1, 3, 1, 2}));
  net.setPreferableBackend(DNN_BACKEND_OPENCV);
  net.setPreferableTarget(DNN_TARGET_CPU);
  net.enableFusion(false);
  net.enableWinograd(false);
  net.enableTF32(false);

  const Mat input = Mat_<float>({1, 3, 1, 2}, {-7, 1, 6, 9, -2, 3});
  f.write("dnn/values", input);
  const auto layer = net.getLayer(gain);
  std::vector<Mat> inputs{input}, outputs{input.clone()};
  layer->finalize(cv::_InputArray(inputs), outputs);
  f.write("dnn/layerWeights", layer->blobs.at(0));
  layer->blobs = {Mat_<float>({1, 3}, {3, 0.5f, -2})};
  f.write("dnn/updatedGain", layer->blobs.at(0));
  net.setInput(input, "values", 0.5, Scalar(2, 4, 1));
  const auto predicted = net.forward("result").clone();
  f.write("dnn/scaled", predicted);
  net.setInput(input, "values", 0.5, Scalar(2, 4, 1));
  std::vector<Mat> last;
  net.forward(last);
  CV_Assert(last.size() == 1 && norm(predicted, last[0]) == 0);

  std::vector<String> types;
  net.getLayerTypes(types);
  String description = layer->name + ":" + layer->type + ":" + net.getLayer("leaky")->type
                       + ":" + net.getLayer(name)->name + ":" + net.getLayer(DictValue(relu))->name;
  for (const auto &v : net.getLayerNames()) description += "/" + v;
  for (const auto &v : types) description += "/" + v;
  for (const auto &v : net.getUnconnectedOutLayersNames()) description += "/" + v;
  text(f, "dnn/layers", description);

  const std::vector<MatShape> shapes{MatShape({1, 3, 1, 2})};
  const std::vector<MatType> depths{CV_32F};
  size_t weights, blobs;
  net.getMemoryConsumption(shapes, depths, weights, blobs);
  numbers(f, "dnn/network", {double(empty), double(net.empty()), double(net.getModelFormat()),
                              double(relu), double(gain), double(output), double(net.getLayerId("gain")),
                              double(net.getLayersCount("ReLU")), double(net.getUnconnectedOutLayers().at(0)),
                              double(layer->preferableTarget), double(net.getLayer(0)->outputNameToIndex("values")),
                              double(net.getFLOPS(shapes, depths)), double(weights), double(blobs)});

  net.setParam(gain, 0, Mat_<float>({1, 3}, {8, -9, 0.125f}));
  f.write("dnn/byNumber", net.getParam("gain", 0));
  net.setParam("gain", 0, Mat_<float>({1, 3}, {0.5f, 4, 7}));
  f.write("dnn/byName", net.getParam(gain));

  const MediaDirectory directory;
  const auto dot = directory.file("layers.dot"), pbtxt = directory.file("layers.pbtxt");
  net.dumpToFile(dot);
  net.dumpToPbtxt(pbtxt);
  auto read = [](const String &path) {
    std::ifstream file(path);
    return String(std::istreambuf_iterator<char>(file), {});
  };
  CV_Assert(net.dump() == read(dot));
  text(f, "dnn/dot", net.dump());
  text(f, "dnn/pbtxt", read(pbtxt));
}

}  // namespace generated
