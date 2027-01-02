// Preconditions and file handling for the point cloud module.
#ifndef LCV_POINT_CLOUD_HPP
#define LCV_POINT_CLOUD_HPP

#include "lcv_runtime.hpp"
#include <opencv2/ptcloud.hpp>

#include <cstdio>
#include <filesystem>
#include <map>
#include <set>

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

/// The volumes index the image with the depth coordinates. Those with color read three Floats per pixel.
inline bool volumeInputsFit(const cv::Mat &depth, const cv::Mat &image, bool colored) {
  return !depth.empty() && depth.channels() == 1 &&
         (!colored || (image.type() == CV_32FC3 && image.size() == depth.size()));
}

/// The frame overload forwards to the same integrator as the matrices.
inline bool volumeInputsFit(const cv::OdometryFrame &frame, bool colored) {
  cv::Mat depth, image;
  frame.getDepth(depth);
  frame.getImage(image);
  return volumeInputsFit(depth, image, colored);
}

/// The levels of an odometry, and how many of them have a gradient limit. Only color needs those.
inline std::pair<size_t, size_t> levelCounts(const cv::OdometrySettings &settings, cv::OdometryType type) {
  std::vector<int> iterations;
  std::vector<float> gradients;
  settings.getIterCounts(iterations);
  settings.getMinGradientMagnitudes(gradients);
  return {iterations.size(), type == cv::OdometryType::DEPTH ? SIZE_MAX : gradients.size()};
}

inline size_t pyramidLevels(const cv::OdometryFrame &frame, cv::OdometryFramePyramidType kind) {
  cv::Mat image;
  size_t level = 0;
  for (; frame.getPyramidAt(image, kind, level), !image.empty(); ++level) {}
  return level;
}

/// Preparation keeps the pyramids that a frame already has, but walks through the levels in the settings.
inline bool frameCanBePrepared(const cv::OdometryFrame &frame, size_t levels, size_t gradients) {
  const size_t present = pyramidLevels(frame, cv::PYR_DEPTH);
  return (present == 0 || present >= levels) && pyramidLevels(frame, cv::PYR_IMAGE) <= gradients;
}

/// OpenCV indexes the source with positions in the target, and takes missing pyramids for empty images.
inline bool framesFit(const cv::OdometryFrame &source, const cv::OdometryFrame &target, cv::OdometryType type,
                      cv::OdometryAlgoType algorithm, size_t levels) {
  cv::Mat from, to;
  source.getDepth(from);
  target.getDepth(to);
  std::vector<cv::OdometryFramePyramidType> first{cv::PYR_DEPTH, cv::PYR_MASK, cv::PYR_CLOUD}, second{cv::PYR_DEPTH};
  if (type != cv::OdometryType::DEPTH) {
    first.push_back(cv::PYR_IMAGE);
    second.insert(second.end(), {cv::PYR_IMAGE, cv::PYR_DIX, cv::PYR_DIY, cv::PYR_TEXMASK});
  }
  if (algorithm == cv::OdometryAlgoType::FAST) {
    first.push_back(cv::PYR_NORM);
    second.insert(second.end(), {cv::PYR_CLOUD, cv::PYR_NORM});
  } else if (type != cv::OdometryType::RGB) {
    second.insert(second.end(), {cv::PYR_CLOUD, cv::PYR_NORM, cv::PYR_NORMMASK});
  }
  const auto prepared = [levels](const cv::OdometryFrame &frame, const auto &kinds) {
    return std::all_of(kinds.begin(), kinds.end(), [&](auto kind) { return pyramidLevels(frame, kind) >= levels; });
  };
  return from.size() == to.size() && prepared(source, first) && prepared(target, second);
}

/// SRI looks at the column before the middle one, and divides by the steps between rows and columns.
inline bool sphereFits(const cv::RgbdNormals &normals) {
  return normals.getMethod() != cv::RgbdNormals::RGBD_NORMALS_METHOD_SRI || (normals.getRows() > 1 && normals.getCols() > 1);
}

/// The cube that OpenCV builds around a point cloud. Depth 0 marks a cloud it can't hold.
struct OctreeCube {
  cv::Point3f origin;
  double resolution = 0;
  int depth = 0;
};

/// OpenCV 5.1.0 finds a point's cell from the lowest `depth` bits of its index. A point on the
/// far face of the cube is in bounds, but its index has one more bit, so it lands in another cell.
inline bool octreeHolds(const cv::Point3f &point, const cv::Point3f &origin, double resolution, int depth) {
  const double cells = std::ldexp(1.0, depth);
  for (const float distance : {point.x - origin.x, point.y - origin.y, point.z - origin.z}) {
    const double index = std::floor(distance / resolution);
    if (!(index >= 0 && index < cells)) return false;
  }
  return true;
}

/// Follows cv::Octree::Impl::fill. It rounds the largest extent up to a power of two with an integer
/// shift, so the cube needs a side from 1 to 2^30. The factory with a depth then halves that side.
/// Pass a resolution of 0 to derive it from the depth.
inline OctreeCube octreeCube(const cv::Mat &cloud, double resolution, int depth = 0) {
  const size_t count = cloud.total() * size_t(cloud.channels());
  if (cloud.empty() || cloud.depth() != CV_32F || count % 3) return {};
  // A 3 x N matrix with one channel has a point in each column, except for 3 x 3.
  const bool columns = cloud.channels() == 1 && cloud.dims == 2 && cloud.rows == 3 && cloud.cols != 3;
  const cv::Mat points = columns ? cv::Mat(cloud.t()) : cloud;
  CV_Assert(points.isContinuous());
  const float *value = points.ptr<float>();
  cv::Point3f low(value[0], value[1], value[2]), high = low;
  for (size_t i = 0; i < count; i += 3) {
    const cv::Point3f point(value[i], value[i + 1], value[i + 2]);
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) return {};
    low = {std::min(low.x, point.x), std::min(low.y, point.y), std::min(low.z, point.z)};
    high = {std::max(high.x, point.x), std::max(high.y, point.y), std::max(high.z, point.z)};
  }
  const double extent = std::max({high.x - low.x, high.y - low.y, high.z - low.z});
  const double power = extent > 0 ? std::ceil(std::log2(extent)) : 0;
  if (!(power >= 0 && power <= 30)) return {};
  const double side = std::ldexp(1.0, int(power));
  if (depth > 0) {
    if (depth > 29) return {};
    resolution = side / std::ldexp(1.0, depth + 1);
  } else {
    if (!(resolution > 0 && resolution < side)) return {};
    const double levels = std::ceil(std::log2(side / resolution));
    if (levels > 30) return {};
    depth = int(levels);
  }
  const cv::Point3f origin(float(std::floor(low.x / resolution) * resolution),
                           float(std::floor(low.y / resolution) * resolution),
                           float(std::floor(low.z / resolution) * resolution));
  if (!octreeHolds(low, origin, resolution, depth) || !octreeHolds(high, origin, resolution, depth)) return {};
  return {origin, resolution, depth};
}

/// The outlier filters search an octree whose cells are 1/256 of the diagonal of the cloud's bounding box.
inline bool outliersFit(const cv::Mat &cloud) {
  if (cloud.empty()) return true;
  cv::Mat points, low, high;
  cloud.convertTo(points, CV_32F);
  if (points.channels() == 1 && points.cols != 3) points = points.t();
  if (points.total() * size_t(points.channels()) % 3) return false;
  points = points.reshape(1, int(points.total() * size_t(points.channels()) / 3));
  cv::reduce(points, low, 0, cv::REDUCE_MIN);
  cv::reduce(points, high, 0, cv::REDUCE_MAX);
  return octreeCube(points, std::max(cv::norm(high - low) / 256, 1e-6)).depth > 0;
}

/// OpenCV 5.1.0 removes all copies of a point in one call. Use a wider search radius to
/// accommodate rounding of voxel bounds, then apply deletePoint's per-coordinate tolerance.
inline size_t equalCount(const cv::Octree &tree, const cv::Point3f &point) {
  if (tree.empty()) return 0;
  std::vector<cv::Point3f> near;
  const float reach = std::max({1.f, std::abs(point.x), std::abs(point.y), std::abs(point.z)}) * 1e-3f;
  tree.radiusNNSearch(point, reach, near, cv::noArray());
  return size_t(std::count_if(near.begin(), near.end(), [&](const cv::Point3f &other) {
    return std::abs(point.x - other.x) < 1e-9f && std::abs(point.y - other.y) < 1e-9f &&
           std::abs(point.z - other.z) < 1e-9f;
  }));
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

/// What a point cloud file holds. OpenCV reads past the end of a PLY file and gives up on an invalid
/// OBJ file without an error.
struct PointCloudRecords {
  bool complete = false, exact = false;
  size_t points = 0, faces = 0;
  /// Loading an OBJ file can repeat a point for each face.
  bool match(const cv::Mat &vertices) const {
    return exact ? vertices.total() == points : vertices.empty() == (points == 0);
  }
  bool match(const cv::Mat &vertices, const std::vector<std::vector<int>> &indices) const {
    return match(vertices) && indices.size() == faces && meshFacesFit(indices, vertices.total());
  }
};

/// Reads one number the way cv::PlyDecoder does. Returns false at the end of the file.
inline bool skipNumber(std::istream &file, bool text, const std::string &type, int *count = nullptr) {
  static const std::map<std::string, int> sizes{
      {"char", 1}, {"int8", 1}, {"uchar", 1}, {"uint8", 1}, {"short", 2}, {"int16", 2}, {"ushort", 2}, {"uint16", 2},
      {"int", 4}, {"int32", 4}, {"uint", 4}, {"uint32", 4}, {"float", 4}, {"float32", 4}, {"double", 8}, {"float64", 8}};
  const auto size = sizes.find(type);
  if (size == sizes.end()) return false;
  const auto read = [&](auto value) {
    file >> value;
    if (count) *count = uchar(value);
  };
  if (!text) {
    char bytes[8];
    file.read(bytes, size->second);
    if (count) *count = uchar(bytes[0]);
  } else if (size->second == 1) {
    read(int());
  } else if (size->second == 2) {
    read(ushort());
  } else if (size->second == 8) {
    read(double());
  } else if (type[0] == 'f') {
    read(float());
  } else {
    read(uint());
  }
  return bool(file);
}

inline PointCloudRecords plyRecords(std::istream &file, size_t size) {
  struct Element {
    size_t count = 0;
    std::vector<std::pair<std::string, std::string>> properties;  // the type, and that of a list's length
  } points, faces, other, *element = &other;
  PointCloudRecords records;
  std::string line, word, type, length, name;
  if (!std::getline(file, line) || line.find("ply") == std::string::npos || !std::getline(file, line)) return records;
  std::istringstream(line) >> word >> type;
  const bool text = type == "ascii";
  std::set<std::string> names;
  while (std::getline(file, line) && line.compare(0, 10, "end_header") != 0) {
    std::istringstream words(line);
    words >> word >> type;
    if (word == "element") {
      element = type == "vertex" ? &points : type == "face" ? &faces : &other;
      words >> element->count;
    } else if (word == "property") {
      length.clear();
      if (type == "list") words >> length >> type;
      words >> name;
      if (element == &points) names.insert(name);
      element->properties.emplace_back(type, length);
    }
  }
  records.exact = true;
  records.points = points.count;
  // Each record takes at least a byte.
  if (!names.count("x") || !names.count("y") || !names.count("z") || points.count > size || faces.count > size) return records;
  for (size_t i = 0; i < points.count; ++i)
    for (const auto &property : points.properties)
      if (!skipNumber(file, text, property.first)) return records;
  for (size_t i = 0; i < faces.count; ++i) {
    for (const auto &property : faces.properties) {
      int corners = 1;
      if (!property.second.empty()) {
        if (!skipNumber(file, text, property.second, &corners)) return records;
        // OpenCV splits a face into triangles.
        records.faces += size_t(std::max(corners - 2, 0));
      }
      for (; corners > 0; --corners)
        if (!skipNumber(file, text, property.first)) return records;
    }
  }
  records.complete = true;
  return records;
}

inline PointCloudRecords pointCloudRecords(const std::string &filename) {
  const auto suffix = std::filesystem::path(filename).extension();
  std::ifstream file(filename, std::ios::binary);
  std::error_code error;
  if (suffix == ".ply" || suffix == ".PLY") return plyRecords(file, size_t(std::filesystem::file_size(filename, error)));
  PointCloudRecords records;
  records.complete = suffix == ".obj" || suffix == ".OBJ";
  for (std::string line, word; records.complete && std::getline(file, line); word.clear()) {
    std::istringstream(line) >> word;
    records.points += word == "v";
    records.faces += word == "f";
  }
  return records;
}

/// OpenCV allocates a row for each splat in the header before it reads the first one.
inline bool splatsComplete(const std::string &filename) {
  const auto suffix = std::filesystem::path(filename).extension();
  return suffix == ".splat" || suffix == ".SPLAT" ||
         ((suffix == ".ply" || suffix == ".PLY") && pointCloudRecords(filename).complete);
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
