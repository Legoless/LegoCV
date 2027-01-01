#pragma once

#include "../Generated/Bindings.hpp"

namespace generated {
void coordinates(Fixtures &f, const std::string &name, const std::vector<cv::Mat> &corners);
void boards(Fixtures &f);
void markers(Fixtures &f);
void faces(Fixtures &f);
void qrCodes(Fixtures &f);
void barcodes(Fixtures &f);
void colorCheckers(Fixtures &f);
void calibrationTargets(Fixtures &f);
}  // namespace generated
