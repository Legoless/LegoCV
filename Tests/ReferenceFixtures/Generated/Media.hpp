#pragma once

#include "Bindings.hpp"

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

void imgcodecs(Fixtures &f);
void photo(Fixtures &f);
void photoHDR(Fixtures &f);
void photoColor(Fixtures &f);
void stitching(Fixtures &f);
void videoio(Fixtures &f);

inline void media(Fixtures &f) {
  imgcodecs(f);
  photo(f);
  photoHDR(f);
  photoColor(f);
  stitching(f);
  videoio(f);
}

}  // namespace generated
