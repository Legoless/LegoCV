#pragma once

#include "Media.hpp"

#include <opencv2/dnn.hpp>

namespace generated {

// Save both the test bytes and a file with the extension the importer expects.
inline std::string dnnFile(Fixtures &f, const MediaDirectory &directory,
                           const std::string &name, const std::vector<uchar> &data) {
  f.write("dnn/" + name, cv::Mat(data, true));
  const auto path = directory.file(name);
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char *>(data.data()), data.size());
  CV_Assert(file.flush());
  return path;
}

template <class F>
double dnnError(F action) {
  try {
    action();
  } catch (const cv::Exception &e) {
    return e.code;
  }
  CV_Error(cv::Error::StsError, "Expected an OpenCV exception");
}

void dnnLayers(Fixtures &f);
void dnnGraphs(Fixtures &f);
void dnnImages(Fixtures &f);
void dnnModels(Fixtures &f);
void dnnText(Fixtures &f);

}  // namespace generated
