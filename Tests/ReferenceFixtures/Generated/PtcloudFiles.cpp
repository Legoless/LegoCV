#include "CameraFixtures.hpp"

#include <opencv2/ptcloud.hpp>

#include <cstring>
#include <fstream>
#include <iterator>

namespace generated {

struct TemporaryFile {
  std::string path;
  explicit TemporaryFile(const char *suffix) : path(cv::tempfile(suffix)) {}
  ~TemporaryFile() { std::remove(path.c_str()); }

  std::string bytes() const {
    std::ifstream stream(path, std::ios::binary);
    CV_Assert(stream.good());
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
  }
};

static void meshes(const CameraFixtures &out) {
  const cv::Mat vertices = cv::Mat_<cv::Vec3f>({1, 5}, {
      {0, 0, 0}, {2, 0, 0}, {2, 1, 0}, {0, 1, 0}, {1, 0.5f, 2}});
  const cv::Mat normals = cv::Mat_<cv::Vec3f>({1, 5}, {
      {0, 0, 1}, {0, 1, 0}, {0, 0, -1}, {1, 0, 0}, {0, -1, 0}});
  const cv::Mat colors = cv::Mat_<cv::Vec3f>({1, 5}, {
      {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.25f, 0.5f, 0.75f}, {1, 1, 0}});
  const cv::Mat uv(std::vector<cv::Vec2f>{{0, 0}, {1, 0}, {1, 1}, {0, 1}, {0.25f, 0.75f}}, true);
  out.write("fileVertices", vertices);
  out.write("fileNormals", normals);
  out.write("fileColors", colors);
  out.write("fileUV", uv);

  const TemporaryFile ply(".ply");
  cv::savePointCloud(ply.path, vertices, normals, colors);
  text(out.f, "ptcloud/ply", ply.bytes());
  cv::Mat read, directions, rgb;
  cv::loadPointCloud(ply.path, read, directions, rgb);
  out.write("plyVertices", read);
  out.write("plyNormals", directions);
  out.write("plyRGB", rgb);

  const TemporaryFile obj(".obj");
  const std::vector<std::vector<int>> faces{{0, 1, 4}, {0, 3, 2, 1}, {2, 3, 4}};
  cv::saveMesh(obj.path, vertices, faces, normals, colors, uv);
  text(out.f, "ptcloud/obj", obj.bytes());
  cv::Mat v, n, c, tex;
  std::vector<std::vector<int>> indices;
  cv::loadMesh(obj.path, v, indices, n, c, tex);
  out.write("objVertices", v);
  out.write("objNormals", n);
  out.write("objColors", c);
  out.write("objUV", tex);
  std::vector<double> data{double(indices.size())};
  for (const auto &face : indices) {
    data.push_back(double(face.size()));
    data.insert(data.end(), face.begin(), face.end());
  }
  out.values("faces", data);
}

static void splats(const CameraFixtures &out) {
  const auto properties = cv::getGaussianSplatPlyPropNames();
  std::string names;
  for (const auto &p : properties) names += p + "\n";
  text(out.f, "ptcloud/properties", names);
  out.values("layout", {double(cv::GAUSSIAN_SPLAT_STRIDE), double(cv::GAUSSIAN_SPLAT_POS),
                         double(cv::GAUSSIAN_SPLAT_COV), double(cv::GAUSSIAN_SPLAT_RGB), double(cv::GAUSSIAN_SPLAT_ALPHA)});
  const cv::Mat attributes = cv::Mat_<float>({2, 14}, {
      1, 2, -3, 0.25f, -0.5f, 0.75f, -0.3f, -0.1f, 0.2f, -0.4f, 1, 0, 0.5f, 0,
      -2, 3, -4, 1.5f, 0.125f, -1, 0.6f, -0.7f, -0.25f, 0, 0.75f, 0.125f, 0, -0.5f});
  out.write("attributes", attributes);
  cv::Mat decoded;
  cv::decodeGaussianSplats(attributes, decoded);
  out.write("decoded", decoded);

  cv::Mat bytes(1, 32, CV_8U);
  const float positionScale[] = {2, -1, 3.5f, 0.125f, 1, 0.25f};
  const uchar rgbaRotation[] = {25, 115, 214, 193, 224, 128, 180, 160};
  std::memcpy(bytes.data, positionScale, sizeof(positionScale));
  std::memcpy(bytes.data + sizeof(positionScale), rgbaRotation, sizeof(rgbaRotation));
  out.write("packed", bytes);
  cv::decodeGaussianSplatsPacked(bytes, decoded);
  out.write("unpacked", decoded);
  const TemporaryFile file(".splat");
  std::ofstream stream(file.path, std::ios::binary);
  stream.write(reinterpret_cast<const char *>(bytes.data), 32);
  stream.close();
  cv::loadGaussianSplats(file.path, decoded);
  out.write("loadedSplats", decoded);
}

static void rasterization(const CameraFixtures &out) {
  const cv::Mat vertices = cv::Mat_<float>({4, 3}, {-1.3f, -0.8f, -2, 0.9f, -1, -2.5f, 0.2f, 1.1f, -1.6f, 1.1f, 0.8f, -3});
  const cv::Mat colors = cv::Mat_<float>({4, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0});
  const cv::Mat indices = cv::Mat_<int>({2, 3}, {0, 1, 2, 1, 2, 3});
  const cv::Mat camera = cv::Mat::eye(4, 4, CV_32F);
  out.write("renderVertices", vertices);
  out.write("renderColors", colors);
  out.write("renderIndices", indices);
  out.write("cameraPose", camera);
  cv::Mat color(13, 19, CV_32FC3, cv::Scalar(0.125, 0.25, 0.5));
  cv::Mat depth(13, 19, CV_32F, cv::Scalar(8));
  depth.at<float>(6, 9) = 0.5f;
  out.write("background", color);
  out.write("zBuffer", depth);
  cv::Mat onlyColor = color.clone(), onlyDepth(13, 19, CV_32F, cv::Scalar(1));
  cv::triangleRasterize(vertices, indices, colors, color, depth, camera, 1.4, 0.25, 8);
  out.write("rendered", color);
  out.write("renderedZ", depth);
  cv::TriangleRasterizeSettings settings;
  settings.setShadingType(cv::RASTERIZE_SHADING_FLAT)
          .setCullingMode(cv::RASTERIZE_CULLING_NONE)
          .setGlCompatibleMode(cv::RASTERIZE_COMPAT_INVDEPTH);
  cv::triangleRasterizeDepth(vertices, indices, onlyDepth, camera, 1.4, 0.25, 8, settings);
  cv::triangleRasterizeColor(vertices, indices, colors, onlyColor, camera, 1.4, 0.25, 8, settings);
  out.write("depthOnly", onlyDepth);
  out.write("colorOnly", onlyColor);
  out.values("modes", {double(cv::RASTERIZE_SHADING_FLAT), double(cv::RASTERIZE_CULLING_NONE),
                        double(cv::RASTERIZE_COMPAT_INVDEPTH)});
}

void pointFiles(Fixtures &f) {
  const CameraFixtures out{f, "ptcloud/"};
  meshes(out);
  splats(out);
  rasterization(out);
}

}  // namespace generated
