#pragma once

#include "MediaNetworks.hpp"

namespace generated::network {

// TensorProto, as opposed to the ValueInfoProto used for a graph input.
inline Bytes floats(const Bytes &name, const std::vector<int> &dims, const std::vector<float> &values) {
  Bytes data;
  for (int d : dims) data += integer(1, d);
  const Bytes raw(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
  return data + integer(2, 1) + message(8, name) + message(9, raw);
}

inline std::vector<uchar> branches() {
  // Opposite signs on the two subtractions distinguish swapped inputs. Split
  // has two outputs of different sizes. The first is not the first graph output.
  Bytes graph = message(2, "branches");
  for (auto input : {"left", "right"}) graph += message(11, tensor(input, {1, 6}));
  graph += node("Sub", {"left", "right"}, "delta");
  graph += node("Sub", {"right", "left"}, "reverse");
  graph += message(1, message(1, "delta") + message(2, "short") + message(2, "long") +
                          message(4, "Split") + attribute("axis", 1) + list("split", {2, 4}));
  graph += message(12, tensor("reverse", {1, 6}));
  graph += message(12, tensor("long", {1, 4}));
  graph += message(12, tensor("short", {1, 2}));
  return model(graph);
}

inline std::vector<uchar> external() {
  // Six floats between two sentinels in a separate file. TensorProto
  // external_data entries are key-value pairs. DataLocation.EXTERNAL is 1.
  Bytes graph = message(2, "external") + message(11, tensor("values", {1, 6}));
  Bytes bias = integer(1, 1) + integer(1, 6) + integer(2, 1) + message(8, "bias") + integer(14, 1);
  bias += message(13, message(1, "location") + message(2, "bias.bin"));
  bias += message(13, message(1, "offset") + message(2, "4"));
  bias += message(13, message(1, "length") + message(2, "24"));
  graph += message(5, bias) + node("Add", {"values", "bias"}, "shifted");
  graph += message(12, tensor("shifted", {1, 6}));
  return model(graph);
}

inline std::vector<uchar> quantized() {
  // An unsigned 8-bit tensor with a nonzero zero point. Expose both the
  // quantized codes and their reconstruction, including saturation at each end.
  Bytes graph = message(2, "quantized") + message(11, tensor("samples", {1, 6}));
  graph += message(5, floats("scale", {}, {0.25f}));
  graph += message(5, integer(2, 2) + message(8, "zero") + message(9, Bytes(1, char(13))));
  graph += node("QuantizeLinear", {"samples", "scale", "zero"}, "codes");
  graph += node("DequantizeLinear", {"codes", "scale", "zero"}, "reconstructed");
  graph += message(12, tensor("codes", {1, 6}, 2)) + message(12, tensor("reconstructed", {1, 6}));
  return model(graph);
}

inline std::vector<uchar> attention() {
  // ONNX added Attention in opset 23. Feed a single four-element token at a time.
  Bytes graph = message(2, "attention");
  for (auto input : {"query", "key", "value"}) graph += message(11, tensor(input, {1, 1, 1, 4}));
  graph += node("Attention", {"query", "key", "value"}, "weighted", attribute("is_causal", 1));
  graph += message(12, tensor("weighted", {1, 1, 1, 4}));
  const Bytes bytes = integer(1, 11) + message(8, integer(2, 23)) + message(7, graph);
  return {bytes.begin(), bytes.end()};
}

inline std::vector<uchar> cache() {
  // OpenCV routes present.* to past_key_values.* on the next forward pass.
  Bytes graph = message(2, "running");
  for (auto input : {"step", "past_key_values.0"}) graph += message(11, tensor(input, {1, 3}));
  graph += node("Add", {"step", "past_key_values.0"}, "present.0");
  graph += message(12, tensor("present.0", {1, 3}));
  return model(graph);
}

inline std::vector<uchar> vision() {
  // Dense class scores and their spatial averages, from the same three channels.
  Bytes graph = message(2, "vision") + message(11, tensor("pixels", {1, 3, 2, 4}));
  graph += node("Relu", {"pixels"}, "heat");
  graph += node("GlobalAveragePool", {"heat"}, "classes");
  graph += message(12, tensor("heat", {1, 3, 2, 4}));
  graph += message(12, tensor("classes", {1, 3, 1, 1}));
  return model(graph);
}

inline std::vector<uchar> detector() {
  // OpenCV's DetectionOutput extension expects offsets, class probabilities
  // and prior boxes. The two predictions have different classes and sizes.
  Bytes graph = message(2, "detector") + message(11, tensor("offsets", {1, 1, 2, 4}));
  graph += message(5, floats("prob", {1, 6}, {0, 0.875f, 0.125f, 0.125f, 0.25f, 0.625f}));
  graph += message(5, floats("priors", {1, 1, 8}, {0.125f, 0.25f, 0.5f, 0.75f, 0.625f, 0, 0.875f, 0.5f}));
  const float threshold = 0.5f;
  const Bytes raw(reinterpret_cast<const char *>(&threshold), sizeof(float));
  // A float in AttributeProto uses field 2 with fixed32 wire type 5 (key 21).
  const auto options = message(3, "boxes") + attribute("num_classes", 3) + attribute("keep_top_k", 2) +
                       attribute("background_label_id", 0) + attribute("share_location", 1) +
                       attribute("variance_encoded_in_target", 1) + attribute("code_type", 1) +
                       message(5, message(1, "nms_threshold") + Bytes(1, 21) + raw + integer(20, 1));
  graph += node("DetectionOutput", {"offsets", "prob", "priors"}, "boxes", options);
  graph += message(12, tensor("boxes", {1, 1, 2, 7}));
  return model(graph);
}

inline std::vector<uchar> reshapeImage(int rows, int cols, const std::vector<int> &dims) {
  Bytes graph = message(2, "reshape") + message(11, tensor("image", {1, 1, rows, cols}));
  graph += shape("layout", dims);
  graph += node("Reshape", {"image", "layout"}, "result");
  graph += message(12, tensor("result", dims));
  return model(graph);
}

inline std::vector<uchar> east() {
  // Score each pixel and predict four distances and an angle at each location.
  Bytes graph = message(2, "east") + message(11, tensor("image", {1, 1, 3, 5}));
  graph += node("Sub", {"image", "image"}, "zero");
  graph += message(5, floats("distances", {1, 5, 1, 1}, {1, 4, 2, 3, 0}));
  graph += node("Add", {"zero", "distances"}, "geometry");
  graph += node("Relu", {"image"}, "scores");
  graph += message(12, tensor("geometry", {1, 5, 3, 5}));
  graph += message(12, tensor("scores", {1, 1, 3, 5}));
  return model(graph);
}

}  // namespace generated::network
