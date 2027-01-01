#pragma once

#include "../Fixtures.hpp"

void bindings(Fixtures &f);

namespace generated {

void numbers(Fixtures &f, const std::string &name, const std::vector<double> &values);
void text(Fixtures &f, const std::string &name, const std::string &value);
void bindingImages(Fixtures &f);
void storage(Fixtures &f);
void pointVectors(Fixtures &f);
void outputFlags(Fixtures &f);
void arithmetic(Fixtures &f);
void tensors(Fixtures &f);
void linearAlgebra(Fixtures &f);
void spectra(Fixtures &f);
void runtime(Fixtures &f);
void coreValues(Fixtures &f);
void imageFilters(Fixtures &f);
void imageStatistics(Fixtures &f);
void regionsAndMaps(Fixtures &f);
void drawings(Fixtures &f);
void detectors(Fixtures &f);
void conversions(Fixtures &f);
void stereo(Fixtures &f);
void geometry2D(Fixtures &f);
void geometryEstimation(Fixtures &f);
void geometryEpipolar(Fixtures &f);
void calibration(Fixtures &f);
void pointCloud(Fixtures &f);
void pointFiles(Fixtures &f);
void pointDepth(Fixtures &f);
void pointVolume(Fixtures &f);
void pointSlam(Fixtures &f);
void geometryPose(Fixtures &f);
void modules(Fixtures &f);
void rules(Fixtures &f);

}  // namespace generated
