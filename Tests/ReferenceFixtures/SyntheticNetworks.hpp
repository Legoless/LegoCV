#pragma once

#include "Generated/Media.hpp"
#include "Generated/MediaNetworks.hpp"

namespace generated::network {

// Bind a deterministic prediction to the graph input. Keeping the input live
// makes OpenCV run the preprocessing and forward pass for each test image.
inline Bytes imageGraph(const Bytes &name, const Bytes &input, const std::vector<int> &dims) {
  Bytes graph = message(2, name) + message(11, tensor(input, dims));
  graph += node("ReduceMean", {input}, "mean", list("axes", {1, 2, 3}) + attribute("keepdims", 0));
  return graph + node("Sub", {"mean", "mean"}, "zero");
}

// ONNX TensorProto stores the Float data in little-endian order, like the fixtures.
inline Bytes prediction(const Bytes &name, const std::vector<int> &dims, const std::vector<float> &values,
                        bool indices = false) {
  const auto constant = "data_" + name;
  Bytes data = integer(2, 1) + message(8, constant);
  size_t count = 1;
  for (int n : dims) {
    data += integer(1, n);
    count *= n;
  }
  CV_Assert(count == values.size());
  data += message(9, Bytes(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float)));
  Bytes output = message(5, data) + node("Add", {constant, "zero"}, indices ? "coordinates" : name);
  if (indices) output += node("Cast", {"coordinates"}, name, attribute("to", 7));
  return output + message(12, tensor(name, dims, indices ? 7 : 1));
}

inline std::string writeModel(Fixtures &f, MediaDirectory &files, const std::string &name,
                              const std::vector<uchar> &bytes) {
  f.write("models/" + name, cv::Mat(bytes, true));
  const auto path = files.file(name + ".onnx");
  std::ofstream output(path, std::ios::binary);
  CV_Assert(output.write(reinterpret_cast<const char *>(bytes.data()), bytes.size()));
  return path;
}

}  // namespace generated::network
