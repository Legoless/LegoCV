#ifndef LCV_FLANN_CHECKS_HPP
#define LCV_FLANN_CHECKS_HPP

#include "lcv_runtime.hpp"
#include <cstring>
#include <opencv2/flann.hpp>
#include <opencv2/flann/saving.h>

namespace lcv {

/// OpenCV 5.1.0's LSH loader leaks the saved feature matrix on every load and builds its neighbor
/// table for 20-bit keys before reading the saved key size. Leave other index types and missing
/// or invalid headers to Index::load.
inline bool searchable(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  cvflann::IndexHeader header{};
  if (!file.read(reinterpret_cast<char *>(&header), sizeof header) ||
      std::memcmp(header.signature, FLANN_SIGNATURE_, sizeof(FLANN_SIGNATURE_)) != 0)
    return true;
  int type = header.index_type;
  if (type == cvflann::FLANN_INDEX_AUTOTUNED) {
    // miniflann writes the distance code between the header and the nested index type.
    int distance = 0;
    if (!file.read(reinterpret_cast<char *>(&distance), sizeof distance) ||
        !file.read(reinterpret_cast<char *>(&type), sizeof type))
      return true;
    return type != cvflann::FLANN_INDEX_LSH && type != cvflann::FLANN_INDEX_AUTOTUNED;
  }
  return type != cvflann::FLANN_INDEX_LSH;
}

}  // namespace lcv
#endif
