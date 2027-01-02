#include "Media.hpp"

#include <opencv2/stitching.hpp>

namespace generated {
namespace {

using namespace cv;

std::vector<Mat> crops() {
  // Overlap by 88 pixels. A fixed integer sequence gives ORB distinct corners
  // without a test image or architecture-specific random-number generator.
  Mat picture(112, 168, CV_8UC3);
  uint32_t state = 783;
  for (int y = 0; y < picture.rows; ++y)
    for (int x = 0; x < picture.cols; ++x) {
      state = 1664525u * state + 1013904223u;
      const int sample = state >> 24;
      picture.at<Vec3b>(y, x) = Vec3b(sample, (sample + 2 * x) % 256, (2 * y + sample) % 256);
    }
  return {picture(Rect(0, 0, 128, 112)).clone(), picture(Rect(40, 0, 128, 112)).clone()};
}

std::vector<double> settings(const Ptr<Stitcher> &stitcher) {
  return {stitcher->registrationResol(), stitcher->seamEstimationResol(), stitcher->compositingResol(),
          stitcher->panoConfidenceThresh(), double(stitcher->waveCorrection()),
          double(stitcher->interpolationFlags()), stitcher->workScale()};
}

Ptr<Stitcher> configured(Stitcher::Mode mode) {
  auto stitcher = Stitcher::create(mode);
  stitcher->setRegistrationResol(0.25);
  stitcher->setSeamEstimationResol(0.18);
  stitcher->setCompositingResol(0.12);
  stitcher->setPanoConfidenceThresh(0.5);
  stitcher->setInterpolationFlags(INTER_NEAREST);
  stitcher->setWaveCorrection(mode == Stitcher::PANORAMA);
  return stitcher;
}

std::vector<Mat> negatives(const std::vector<Mat> &images) {
  std::vector<Mat> result;
  for (const auto &image : images) result.push_back(Scalar::all(255) - image);
  return result;
}

// A mask without a set pixel leaves one of three images without features, so OpenCV drops it.
void droppedImage(Fixtures &f) {
  const auto pair = crops();
  const Mat all(pair[0].size(), CV_8U, Scalar(255)), none = Mat::zeros(pair[0].size(), CV_8U);
  for (bool first : {true, false}) {
    const std::string name = first ? "stitching/withoutFirst" : "stitching/withoutLast";
    const std::vector<Mat> images = first ? std::vector<Mat>{pair[0], pair[0], pair[1]}
                                          : std::vector<Mat>{pair[0], pair[1], pair[1]};
    const std::vector<Mat> masks = first ? std::vector<Mat>{none, all, all} : std::vector<Mat>{all, all, none};
    const auto stitcher = configured(Stitcher::SCANS);
    setRNGSeed(823);
    CV_Assert(stitcher->estimateTransform(images, masks) == Stitcher::OK);
    std::vector<double> numbersOfImages;
    for (int i : stitcher->component()) numbersOfImages.push_back(i);
    numbers(f, name + "Component", numbersOfImages);
    Mat output, again;
    CV_Assert(stitcher->composePanorama(output) == Stitcher::OK);
    f.write(name, output);
    const auto direct = configured(Stitcher::SCANS);
    setRNGSeed(823);
    CV_Assert(direct->stitch(images, masks, again) == Stitcher::OK && norm(output, again, NORM_INF) == 0);

    // composePanorama(images) keeps only the images it stitched, but looks them up with the numbers
    // from component(). That works if the kept images are the first ones. With [1, 2] it would read
    // behind the end of its two images, so estimate the transform from the pair instead.
    if (first) {
      setRNGSeed(823);
      CV_Assert(stitcher->estimateTransform(pair) == Stitcher::OK);
    }
    CV_Assert(stitcher->composePanorama(negatives(pair), output) == Stitcher::OK);
    f.write(name + "Negative", output);
  }
}

}  // namespace

void panorama(Fixtures &f) {
  const auto images = crops();
  std::vector<Mat> masks(2, Mat(images[0].size(), CV_8U, Scalar(255)));
  const auto initial = Stitcher::create();
  numbers(f, "stitching/defaults", settings(initial));
  Mat output;
  const auto tooFew = initial->stitch(std::vector<Mat>{images[0]}, output);
  CV_Assert(output.empty());
  CV_Assert(initial->stitch(std::vector<Mat>{images[0]}, noArray(), output) == tooFew);
  CV_Assert(initial->estimateTransform(std::vector<Mat>{images[0]}, noArray()) == tooFew);
  numbers(f, "stitching/status", {double(tooFew), Stitcher::OK, Stitcher::SCANS});
  for (auto mode : {Stitcher::PANORAMA, Stitcher::SCANS}) {
    const std::string name = mode == Stitcher::PANORAMA ? "panorama" : "scans";
    const auto stitcher = configured(mode);
    setRNGSeed(823);
    CV_Assert(stitcher->estimateTransform(images, masks) == Stitcher::OK);
    numbers(f, "stitching/" + name + "Settings", settings(stitcher));
    const auto indices = stitcher->component();
    const auto cameras = stitcher->cameras();
    CV_Assert(indices.size() == 2 && cameras.size() == 2);
    numbers(f, "stitching/" + name + "Component", {double(indices[0]), double(indices[1])});
    for (size_t i = 0; i < cameras.size(); ++i) {
      const auto &camera = cameras[i];
      const std::string prefix = "stitching/" + name + std::to_string(i);
      numbers(f, prefix, {camera.focal, camera.aspect, camera.ppx, camera.ppy});
      f.write(prefix + "Rotation", camera.R);
      f.write(prefix + "Translation", camera.t);
    }
    CV_Assert(stitcher->composePanorama(output) == Stitcher::OK);
    f.write("stitching/" + name, output);
    Mat replacement;
    CV_Assert(stitcher->composePanorama(images, replacement) == Stitcher::OK);
    CV_Assert(norm(output, replacement, NORM_INF) == 0);

    const auto direct = configured(mode);
    setRNGSeed(823);
    const auto status = mode == Stitcher::PANORAMA ? direct->stitch(images, replacement)
                                                   : direct->stitch(images, masks, replacement);
    CV_Assert(status == Stitcher::OK && norm(output, replacement, NORM_INF) == 0);
  }
  droppedImage(f);
}

}  // namespace generated
