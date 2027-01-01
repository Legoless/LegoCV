#pragma once

#include <opencv2/core.hpp>

// Tiny, weight-free ONNX graphs. The fixture program constructs the protobuf
// fields itself so generating the inputs requires neither downloads nor ONNX tools.
namespace generated::network {

using Bytes = std::string;

inline Bytes varint(size_t n) {
  Bytes bytes;
  while (n >= 128) {
    bytes.push_back(char((n & 127) | 128));
    n >>= 7;
  }
  bytes.push_back(char(n));
  return bytes;
}

inline Bytes integer(int field, int n) { return varint(field << 3) + varint(n); }
inline Bytes message(int field, const Bytes &data) {
  return varint((field << 3) | 2) + varint(data.size()) + data;
}

inline Bytes tensor(const Bytes &name, const std::vector<int> &sizes, int type = 1) {
  Bytes shape;
  for (int n : sizes) shape += message(1, integer(1, n));
  return message(1, name) + message(2, message(1, integer(1, type) + message(2, shape)));
}

inline Bytes attribute(const Bytes &name, int n) {
  return message(5, message(1, name) + integer(3, n) + integer(20, 2));
}

inline Bytes list(const Bytes &name, const std::vector<int> &values) {
  Bytes data = message(1, name) + integer(20, 7);
  for (int n : values) data += integer(8, n);
  return message(5, data);
}

inline Bytes node(const Bytes &op, const std::vector<Bytes> &inputs, const Bytes &output, const Bytes &options = "") {
  Bytes data;
  for (const auto &name : inputs) data += message(1, name);
  return message(1, data + message(2, output) + message(4, op) + options);
}

inline std::vector<uchar> model(const Bytes &graph) {
  // ModelProto IR 7, opset 11.
  const Bytes bytes = integer(1, 7) + message(8, integer(2, 11)) + message(7, graph);
  return {bytes.begin(), bytes.end()};
}

inline std::vector<uchar> matching() {
  // Supply pairs and scores through the two descriptor inputs. The matcher
  // supplies the other two inputs (keypoints). They cancel out exactly.
  Bytes graph = message(2, "pairs");
  for (auto input : {"kpts0", "kpts1", "desc0", "desc1"})
    graph += message(11, tensor(input, {1, 3, 2}));
  graph += node("Sub", {"kpts0", "kpts0"}, "zero0");
  graph += node("Sub", {"kpts1", "kpts1"}, "zero1");
  graph += node("Add", {"desc0", "zero0"}, "pairs");
  graph += node("Add", {"desc1", "zero1"}, "scores");
  graph += node("Flatten", {"pairs"}, "indices", attribute("axis", 2));
  graph += node("Cast", {"indices"}, "matches0", attribute("to", 7));  // INT64
  graph += node("ReduceMax", {"scores"}, "mscores0", list("axes", {2}) + attribute("keepdims", 0));
  graph += message(12, tensor("matches0", {3, 2}, 7)) + message(12, tensor("mscores0", {1, 3}));
  return model(graph);
}

inline std::vector<uchar> tracking() {
  // Pool the template and search image to the same grid. Use the pooled
  // intensities as confidence and size, with a zero offset in both directions.
  Bytes graph = message(2, "tracking");
  graph += message(11, tensor("template", {1, 3, 128, 128}));
  graph += message(11, tensor("search", {1, 3, 256, 256}));
  graph += node("AveragePool", {"template"}, "a", list("kernel_shape", {8, 8}) + list("strides", {8, 8}));
  graph += node("AveragePool", {"search"}, "b", list("kernel_shape", {16, 16}) + list("strides", {16, 16}));
  graph += node("Add", {"a", "b"}, "combined");
  graph += node("ReduceMean", {"combined"}, "mean", list("axes", {1}));
  graph += node("Sigmoid", {"mean"}, "output1");
  graph += node("Concat", {"output1", "output1"}, "output2", attribute("axis", 1));
  graph += node("Sub", {"output2", "output2"}, "output3");
  graph += message(12, tensor("output1", {1, 1, 16, 16}));
  for (auto output : {"output2", "output3"}) graph += message(12, tensor(output, {1, 2, 16, 16}));
  return model(graph);
}

}  // namespace generated::network
