// The results that Tests/LegoCVTests compares LegoCV with, made by OpenCV alone.
//
// Regenerate all of them:  swift run ReferenceFixtures Tests/LegoCVTests/Fixtures
//
// To cover another function, call `f.write("module/name", result)` in the file of its module, or
// add a file with a function like `imgproc` and call it in main.cpp. Keep the files small: use one of
// the two inputs, or a few values. In Swift, `try expect(result, matches: "module/name")` compares.
#pragma once

#include <filesystem>
#include <string>

#include <opencv2/core.hpp>

class Fixtures {
 public:
  explicit Fixtures(std::filesystem::path directory);

  /// 64 x 80, BGR: gradients, flat shapes and noise.
  cv::Mat scene;
  /// 160 x 200, grey: rectangles with texture. Large enough for feature detectors.
  cv::Mat corners;

  /// A text line `LCVF <element type> <channels> <dimensions> <size>...`, then the packed values
  /// in little-endian order.
  void write(const std::string &name, const cv::Mat &m);

 private:
  std::filesystem::path directory;
};

void regions(Fixtures &f);
void imgproc(Fixtures &f);
void features(Fixtures &f);
