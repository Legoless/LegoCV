// Preconditions and file handling for the point cloud module.
#ifndef LCV_POINT_CLOUD_HPP
#define LCV_POINT_CLOUD_HPP

#include "lcv_runtime.hpp"

#include <cstdio>
#include <filesystem>

namespace lcv {

/// OpenCV converts the coordinates to Float before indexing the depth image.
/// A Mat iterator follows the row stride, including for a view into a wider matrix.
inline bool sparseCoordinatesFit(const cv::Mat &points, const cv::Mat &depth) {
  if (points.empty() || points.dims != 2 || points.channels() != 2) return false;
  const cv::Mat_<cv::Vec2f> pixels = points;
  for (const auto &pixel : pixels) {
    if (!(pixel[0] >= 0 && pixel[0] < depth.cols && pixel[1] >= 0 && pixel[1] < depth.rows)) return false;
  }
  return true;
}

inline bool pointAttributesFit(const cv::Mat &vertices, const cv::Mat &normals, const cv::Mat &colors,
                               const cv::Mat &texture = {}) {
  const auto fits = [&](const cv::Mat &values, int channels) {
    return values.type() == CV_MAKETYPE(CV_32F, channels) && values.total() == vertices.total() &&
           (values.rows == 1 || values.cols == 1);
  };
  return !vertices.empty() && fits(vertices, 3) && (normals.empty() || fits(normals, 3)) &&
         (colors.empty() || fits(colors, 3)) && (texture.empty() || fits(texture, 2) || fits(texture, 3));
}

inline bool meshFacesFit(const std::vector<std::vector<int>> &faces, size_t count) {
  for (const auto &face : faces) {
    if (face.size() < 3) return false;
    for (int vertex : face)
      if (vertex < 0 || size_t(vertex) >= count) return false;
  }
  return true;
}

/// Keep the destination intact until the encoder has written all expected records.
/// The temporary file is on the same filesystem and keeps the encoder's extension.
class PointCloudOutput {
  std::filesystem::path destination;
  std::string temporary;
  bool ply;

 public:
  explicit PointCloudOutput(const std::string &filename) : destination(filename) {
    namespace fs = std::filesystem;
    const auto suffix = destination.extension().string();
    ply = suffix == ".ply" || suffix == ".PLY";
    if (filename.find('\0') != std::string::npos || !(ply || suffix == ".obj" || suffix == ".OBJ"))
      fail(cv::Error::StsBadArg, "Expected an OBJ or PLY destination", "");
    const auto status = fs::symlink_status(destination);
    if (fs::exists(status) && (!fs::is_regular_file(status) || !writable(filename)))
      fail(cv::Error::StsError, "Cannot write to the destination", "");
    temporary = (destination.parent_path() / (".legocv-" + std::to_string(cv::getTickCount()) + suffix)).string();
    auto *file = std::fopen(temporary.c_str(), "wbx");
    if (!file) fail(cv::Error::StsError, "Cannot create a file in the destination directory", "");
    std::fclose(file);
  }
  PointCloudOutput(const PointCloudOutput &) = delete;
  PointCloudOutput &operator=(const PointCloudOutput &) = delete;
  ~PointCloudOutput() {
    if (!temporary.empty()) std::remove(temporary.c_str());
  }

  const std::string &path() const { return temporary; }

  void commit(size_t vertices, size_t normals, size_t faces = 0, size_t texture = 0) {
    // Both encoders write text. PLY puts all attributes on the vertex line.
    std::ifstream input(temporary, std::ios::binary);
    std::string line;
    if (ply) {
      while (std::getline(input, line) && line != "end_header") {}
    } else {
      std::getline(input, line);  // comment
      std::getline(input, line);  // object name
    }
    const size_t records = vertices + faces + (ply ? 0 : normals + texture);
    for (size_t i = 0; i < records; ++i) {
      if (!std::getline(input, line) || input.eof() || line.empty())
        fail(cv::Error::StsError, "OpenCV did not write the complete point cloud", "");
    }
    input.close();
    namespace fs = std::filesystem;
    const auto status = fs::symlink_status(destination);
    if (fs::exists(status)) fs::permissions(temporary, status.permissions());
    fs::rename(temporary, destination);
    temporary.clear();
  }
};

}  // namespace lcv

#endif
