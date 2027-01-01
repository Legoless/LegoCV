#include "Fixtures.hpp"
#include "Generated/Bindings.hpp"
#include "Generated/Media.hpp"
#include "Objdetect/Checks.hpp"

#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace {

// Plain arithmetic, so the inputs never depend on OpenCV.
struct Noise {
  uint32_t state;
  int operator()(int range) {
    state = state * 1664525u + 1013904223u;
    return static_cast<int>((state >> 16) % static_cast<uint32_t>(range));
  }
};

cv::Mat makeScene() {
  cv::Mat m(64, 80, CV_8UC3);
  Noise noise{1};
  for (int y = 0; y < m.rows; ++y)
    for (int x = 0; x < m.cols; ++x) {
      int b = x * 3, g = y * 4 - 1, r = (x + y) * 255 / 142;
      if (x >= 16 && x < 44 && y >= 12 && y < 36) b = 20, g = 200, r = 90;
      if ((x - 56) * (x - 56) + (y - 42) * (y - 42) < 150) b = 240, g = 30, r = 220;
      auto &p = m.at<cv::Vec3b>(y, x);
      p = cv::Vec3b(cv::saturate_cast<uchar>(b + noise(9) - 4), cv::saturate_cast<uchar>(g + noise(9) - 4),
                    cv::saturate_cast<uchar>(r + noise(9) - 4));
    }
  return m;
}

cv::Mat makeCorners() {
  cv::Mat m(160, 200, CV_8UC1, cv::Scalar(40));
  Noise noise{2};
  for (int i = 0; i < 24; ++i) {
    const int x0 = 20 + noise(140), y0 = 20 + noise(100), w = 8 + noise(30), h = 8 + noise(30), level = 60 + noise(190);
    for (int y = y0; y < std::min(y0 + h, m.rows); ++y)
      for (int x = x0; x < std::min(x0 + w, m.cols); ++x) m.at<uchar>(y, x) = static_cast<uchar>(level - (x * y) % 23);
  }
  return m;
}

const char *elementName(int depth) {
  switch (depth) {
    case CV_8U: return "uint8";
    case CV_8S: return "int8";
    case CV_16U: return "uint16";
    case CV_16S: return "int16";
    case CV_32U: return "uint32";
    case CV_32S: return "int32";
    case CV_64U: return "uint64";
    case CV_64S: return "int64";
    case CV_16F: return "float16";
    case CV_16BF: return "bfloat16";
    case CV_32F: return "float32";
    case CV_64F: return "float64";
    case CV_Bool: return "bool";
    default: throw std::invalid_argument(std::string("No fixture format for ") + cv::depthToString(depth));
  }
}

}  // namespace

Fixtures::Fixtures(std::filesystem::path path)
    : scene(makeScene()), corners(makeCorners()), directory(std::move(path)) {
  write("input/scene", scene);
  write("input/corners", corners);
}

void Fixtures::write(const std::string &name, const cv::Mat &m) {
  const cv::Mat packed = m.isContinuous() ? m : m.clone();
  std::string header = std::string("LCVF ") + elementName(m.depth()) + " " + std::to_string(m.channels()) + " " +
                       std::to_string(m.dims);
  for (int i = 0; i < m.dims; ++i) header += " " + std::to_string(m.size[i]);

  const auto path = directory / (name + ".lcvf");
  std::filesystem::create_directories(path.parent_path());
  std::ofstream file(path, std::ios::binary);
  file << header << "\n";
  file.write(reinterpret_cast<const char *>(packed.data),
             static_cast<std::streamsize>(packed.total() * packed.elemSize()));
  if (!file.flush()) throw std::runtime_error("Could not write " + path.string());
  std::printf("%-40s %s\n", name.c_str(), header.c_str());
}

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: swift run ReferenceFixtures Tests/LegoCVTests/Fixtures\n");
    return 2;
  }
  try {
    std::printf("OpenCV %s\n", cv::getVersionString().c_str());
    Fixtures f(argv[1]);
    imgproc(f);
    features(f);
    bindings(f);
    generated::media(f);
    generated::boards(f);
    generated::markers(f);
    generated::faces(f);
    generated::qrCodes(f);
    generated::barcodes(f);
    generated::colorCheckers(f);
    generated::calibrationTargets(f);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
