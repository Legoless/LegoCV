#pragma once

#include "Bindings.hpp"

namespace generated {

// Store a list of like-shaped per-view matrices as one fixture. Its leading
// dimension is the number of views. The remaining shape and channels stay intact.
struct CameraFixtures {
  Fixtures &f;
  std::string prefix;

  void write(const std::string &name, const cv::Mat &matrix) const {
    f.write("Generated/" + prefix + name, matrix);
  }

  void values(const std::string &name, const std::vector<double> &data) const {
    numbers(f, prefix + name, data);
  }

  void views(const std::string &name, const std::vector<cv::Mat> &matrices) const {
    CV_Assert(!matrices.empty());
    const auto &first = matrices.front();
    std::vector<int> shape{static_cast<int>(matrices.size())};
    for (int i = 0; i < first.dims; ++i) shape.push_back(first.size[i]);
    cv::Mat stack(static_cast<int>(shape.size()), shape.data(), first.type());
    for (int i = 0; i < shape[0]; ++i) {
      const auto &m = matrices[i];
      CV_Assert(m.type() == first.type() && m.size == first.size);
      cv::Mat destination(first.dims, first.size.p, first.type(), stack.ptr(i));
      m.copyTo(destination);
    }
    write(name, stack);
  }
};

}  // namespace generated
