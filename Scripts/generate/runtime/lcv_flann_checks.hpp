#ifndef LCV_FLANN_CHECKS_HPP
#define LCV_FLANN_CHECKS_HPP

#include "lcv_runtime.hpp"
#include <opencv2/flann.hpp>
#include <opencv2/flann/saving.h>

namespace lcv {

/// OpenCV 5.1.0 builds the LSH neighbor table for 20-bit keys before reading the saved key size.
/// Leave other index types and the missing-file return value to Index::load.
inline bool searchable(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  cvflann::IndexHeader header{};
  if (!file.read(reinterpret_cast<char *>(&header), sizeof header) || header.index_type != cvflann::FLANN_INDEX_LSH)
    return true;
  // The distance and table count precede the key size in the native format.
  file.seekg(sizeof(int) + sizeof(unsigned), std::ios::cur);
  unsigned bits = 0;
  return file.read(reinterpret_cast<char *>(&bits), sizeof bits) && bits == 20;
}

}  // namespace lcv
#endif
