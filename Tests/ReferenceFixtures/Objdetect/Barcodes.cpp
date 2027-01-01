#include "Checks.hpp"
#include "../SyntheticNetworks.hpp"

#include <opencv2/objdetect.hpp>

namespace generated {
namespace {

using cv::barcode::BarcodeDetector;

// Render the EAN guard bars, seven-module digits and quiet margins directly.
// The leading 5 of the EAN-13 example selects the LGGLLG parity pattern.
cv::Mat bars(const std::string &left, const std::string &parity, const std::string &right) {
  const std::string digits[] = {"0001101", "0011001", "0010011", "0111101", "0100011",
                                "0110001", "0101111", "0111011", "0110111", "0001011"};
  auto inverse = [](std::string bits) {
    for (char &bit : bits) bit = bit == '1' ? '0' : '1';
    return bits;
  };
  std::string modules = "101";
  for (size_t i = 0; i < left.size(); ++i) {
    auto bits = digits[left[i] - '0'];
    if (parity[i] == 'G') {
      std::reverse(bits.begin(), bits.end());
      bits = inverse(bits);
    }
    modules += bits;
  }
  modules += "01010";
  for (char digit : right) modules += inverse(digits[digit - '0']);
  modules += "101";
  cv::Mat image(150, int(modules.size()) * 2 + 80, CV_8U, cv::Scalar(255));
  for (int i = 0; i < int(modules.size()); ++i)
    if (modules[i] == '1') image(cv::Rect(40 + i * 2, 40, 2, 70)).setTo(0);
  return image;
}

void settings(std::vector<double> &values, const BarcodeDetector &detector) {
  std::vector<float> scales;
  detector.getDetectorScales(scales);
  values.insert(values.end(), {detector.getDownsamplingThreshold(), detector.getGradientThreshold(), double(scales.size())});
  values.insert(values.end(), scales.begin(), scales.end());
}

std::vector<uchar> upsample() {
  using namespace network;
  // The EAN-13 crop is 216 x 48. Replace learned super-resolution with
  // a twofold nearest-neighbor enlargement using four identical planes.
  Bytes graph = message(2, "double") + message(11, tensor("input", {1, 1, 48, 216}));
  graph += node("Concat", {"input", "input", "input", "input"}, "copies", attribute("axis", 1));
  graph += node("DepthToSpace", {"copies"}, "pixels", attribute("blocksize", 2));
  graph += message(12, tensor("pixels", {1, 1, 96, 432}));
  return model(graph);
}

void read(Fixtures &f, const std::string &name, const BarcodeDetector &detector, const cv::Mat &image) {
  cv::Mat points;
  std::vector<std::string> content, type;
  CV_Assert(detector.detect(image, points));
  CV_Assert(detector.decodeWithType(image, points, content, type));
  CV_Assert(content.size() == 1 && type.size() == 1 && !content[0].empty());
  text(f, "barcode/" + name, content[0]);
  text(f, "barcode/" + name + "Type", type[0]);
  f.write("barcode/" + name + "Points", points);
  std::vector<std::string> combined, kinds;
  CV_Assert(detector.detectAndDecodeWithType(image, combined, kinds, points));
  CV_Assert(combined == content && kinds == type);
  f.write("barcode/" + name + "Combined", points);
}

}  // namespace

void barcodes(Fixtures &f) {
  const auto eight = bars("1234", "LLLL", "5670");
  const auto thirteen = bars("901234", "LGGLLG", "123457");
  f.write("barcode/eight", eight);
  f.write("barcode/thirteen", thirteen);
  BarcodeDetector detector;
  std::vector<double> values;
  settings(values, detector);
  read(f, "eight", detector, eight);
  detector.setDetectorScales({0.03f, 0.06f, 0.08f}).setGradientThreshold(52).setDownsamplingThreshold(384);
  settings(values, detector);
  read(f, "thirteen", detector, thirteen);
  numbers(f, "barcode/settings", values);

  MediaDirectory files;
  const auto path = network::writeModel(f, files, "upsample", upsample());
  BarcodeDetector model(path);
  model.setDetectorScales({0.03f, 0.06f, 0.08f}).setGradientThreshold(52).setDownsamplingThreshold(384);
  read(f, "upsampled", model, thirteen);
}

}  // namespace generated
