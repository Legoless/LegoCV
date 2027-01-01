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

inline std::vector<uchar> cache() {
  // OpenCV routes present.* to past_key_values.* on the next forward pass.
  Bytes graph = message(2, "running");
  for (auto input : {"step", "past_key_values.0"}) graph += message(11, tensor(input, {1, 3}));
  graph += node("Add", {"step", "past_key_values.0"}, "present.0");
  graph += message(12, tensor("present.0", {1, 3}));
  return model(graph);
}

}  // namespace generated::network
