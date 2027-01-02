#include "Media.hpp"

#include <opencv2/photo/ccm.hpp>

namespace generated {

void photoColor(Fixtures &f) {
  using namespace cv;
  using namespace cv::ccm;
  // Three different permutations of the sample levels keep the fit full rank.
  Mat samples(24, 1, CV_64FC3), target(24, 1, CV_64FC3);
  Mat colored(24, 1, CV_8U), weights(24, 1, CV_64F);
  for (int i = 0; i < samples.rows; ++i) {
    auto &s = samples.at<Vec3d>(i);
    s = Vec3d((i * 13 + 1) % 31, (i * 7 + 4) % 31, (i * 11 + 3) % 31) / 32.0;
    target.at<Vec3d>(i) = Vec3d(0.75 * s[0] + 0.125, 0.5 * s[1] + 0.25, 0.875 * s[2] + 0.0625);
    colored.at<uchar>(i) = i % 4 != 0;
    weights.at<double>(i) = (i % 5) * 0.25;
  }
  f.write("photo/samples", samples);
  f.write("photo/target", target);
  f.write("photo/coloredMask", colored);
  f.write("photo/weights", weights);

  ColorCorrectionModel chart(samples, COLORCHECKER_MACBETH);
  chart.setInitialMethod(INITIAL_METHOD_WHITE_BALANCE);
  chart.setDistance(DISTANCE_CIE76);
  chart.setWeightCoeff(0.5);
  chart.setMaxCount(20);
  chart.setEpsilon(0.00001);
  f.write("photo/chart", chart.compute());
  f.write("photo/chartWeights", chart.getWeights());

  ColorCorrectionModel simple(samples, target, COLOR_SPACE_SRGBL);
  simple.setLinearization(LINEARIZATION_IDENTITY);
  simple.setCcmType(CCM_AFFINE);
  simple.setDistance(DISTANCE_RGBL);
  simple.setEpsilon(1e-12);
  simple.setMaxCount(12000);
  f.write("photo/affine", simple.compute());

  ColorCorrectionModel weighted(samples, target, COLOR_SPACE_SRGBL, colored);
  weighted.setColorSpace(COLOR_SPACE_SRGB);
  weighted.setCcmType(CCM_LINEAR);
  weighted.setDistance(DISTANCE_RGBL);
  weighted.setEpsilon(1e-12);
  weighted.setMaxCount(12000);
  weighted.setLinearization(LINEARIZATION_GAMMA);
  weighted.setLinearizationGamma(1.75);
  weighted.setLinearizationDegree(2);
  weighted.setSaturatedThreshold(0.02, 0.92);
  weighted.setWeightsList(weights);
  weighted.setRGB(false);
  const Mat matrix = weighted.compute();
  CV_Assert(checkRange(matrix) && norm(matrix, weighted.getColorCorrectionMatrix(), NORM_INF) == 0);
  f.write("photo/matrix", matrix);
  f.write("photo/linearInput", weighted.getSrcLinearRGB());
  f.write("photo/linearReference", weighted.getRefLinearRGB());
  f.write("photo/patchMask", weighted.getMask());
  f.write("photo/normalizedWeights", weighted.getWeights());

  Mat corrected;
  const Mat input = f.scene(Rect(5, 3, 8, 8)).clone();
  weighted.correctImage(input, corrected);
  f.write("photo/corrected", corrected);
  // OpenCV 5.1.0 writes the final image even after writing the linear result.
  Mat requestedLinear;
  weighted.correctImage(input, requestedLinear, true);
  CV_Assert(norm(corrected, requestedLinear, NORM_INF) == 0);
  FileStorage file("model.yml", FileStorage::WRITE | FileStorage::MEMORY);
  weighted.write(file);
  FileStorage stored(file.releaseAndGetString(), FileStorage::READ | FileStorage::MEMORY);
  const FileNode node = stored["ColorCorrectionModel"];
  ColorCorrectionModel restored;
  restored.read(node);
  restored.correctImage(input, corrected, true);
  f.write("photo/restored", corrected);
  // A fitted polynomial for each channel. The stored model has to give the same image.
  for (auto type : {LINEARIZATION_COLORPOLYFIT, LINEARIZATION_COLORLOGPOLYFIT}) {
    ColorCorrectionModel curve(samples, target, COLOR_SPACE_SRGBL);
    curve.setLinearization(type);
    curve.setLinearizationDegree(2);
    curve.compute();
    curve.correctImage(input, corrected);
    f.write(type == LINEARIZATION_COLORPOLYFIT ? "photo/polynomial" : "photo/logPolynomial", corrected);
  }
  numbers(f, "photo/loss", {chart.getLoss(), simple.getLoss(), weighted.getLoss(), restored.getLoss()});
  numbers(f, "photo/serialized", {node["gamma"].real(), node["deg"].real(), node["shape"].real(),
                                  node["ccm_type"].real(), node["linear_type"].real(), node["distance"].real()});
}

}  // namespace generated
