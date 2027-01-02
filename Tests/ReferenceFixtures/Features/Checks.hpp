#pragma once

#include "../Generated/Bindings.hpp"

namespace generated {
void flann(Fixtures &f);
void featurePipeline(Fixtures &f);
void detectors(Fixtures &f);
void matchers(Fixtures &f);
void neuralFeatures(Fixtures &f);
void featureRows(Fixtures &f, const std::string &name, const std::vector<cv::KeyPoint> &points,
                 const cv::Mat &descriptors, int norm);
}  // namespace generated
