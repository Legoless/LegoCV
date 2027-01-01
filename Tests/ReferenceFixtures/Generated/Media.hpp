#pragma once

#include "Bindings.hpp"

#include <fstream>
#include <opencv2/core/utility.hpp>

namespace generated {

// Only the small, deterministic references are kept. File codecs also need
// writable paths while the standalone program is running.
class MediaDirectory {
 public:
  MediaDirectory() : path(cv::tempfile()) { CV_Assert(std::filesystem::create_directory(path)); }
  ~MediaDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
  std::string file(const std::string &name) const { return (path / name).string(); }

 private:
  std::filesystem::path path;
};

// A self-contained ONNX graph for factory tests. One ReLU, no trained weights.
// ModelProto IR 7, opset 11. Both values are 1 x 1 float tensors.
inline std::vector<uchar> mediaNetwork() {
  return {
      8, 7, 66, 2, 16, 11, 58, 59,                             // graph
      10, 12, 10, 1, 'x', 18, 1, 'y', 34, 4, 'R', 'e', 'l', 'u',
      18, 1, 'g',
      90, 19, 10, 1, 'x', 18, 14, 10, 12, 8, 1, 18, 8, 10, 2, 8, 1, 10, 2, 8, 1,
      98, 19, 10, 1, 'y', 18, 14, 10, 12, 8, 1, 18, 8, 10, 2, 8, 1, 10, 2, 8, 1};
}

void imgcodecs(Fixtures &f);
void photo(Fixtures &f);
void photoHDR(Fixtures &f);
void photoColor(Fixtures &f);
void stitching(Fixtures &f);
void panorama(Fixtures &f);
void stitchingProjection(Fixtures &f);
void stitchingBlend(Fixtures &f);
void stitchingFeatures(Fixtures &f);
void videoio(Fixtures &f);
void videoTracking(Fixtures &f);
void videoState(Fixtures &f);
void videoFlow(Fixtures &f);

inline void media(Fixtures &f) {
  imgcodecs(f);
  photo(f);
  photoHDR(f);
  photoColor(f);
  stitching(f);
  panorama(f);
  stitchingProjection(f);
  stitchingBlend(f);
  stitchingFeatures(f);
  videoio(f);
  videoTracking(f);
  videoState(f);
  videoFlow(f);
}

}  // namespace generated
