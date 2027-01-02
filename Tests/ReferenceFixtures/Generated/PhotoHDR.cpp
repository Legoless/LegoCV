#include "Media.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

namespace generated {
namespace {

using namespace cv;

void tonemaps(Fixtures &f) {
  Mat hdr(10, 12, CV_32FC3);
  for (int i = 0; i < hdr.rows * hdr.cols; ++i)
    hdr.at<Vec3f>(i) = Vec3f((i % 41) / 32.f, (1 + (13 * i) % 39) / 16.f, (1 + (5 * i) % 63) / 16.f);
  hdr.at<Vec3f>(0)[2] = 4;
  f.write("photo/hdr", hdr);
  auto linear = createTonemap();
  auto drago = createTonemapDrago(1, 0.6f, 0.8f);
  auto reinhard = createTonemapReinhard();
  auto mantiuk = createTonemapMantiuk();
  std::vector<double> settings{linear->getGamma(), drago->getSaturation(), drago->getBias(),
                               reinhard->getIntensity(), reinhard->getLightAdaptation(), reinhard->getColorAdaptation(),
                               mantiuk->getScale(), mantiuk->getSaturation()};
  linear->setGamma(2);
  drago->setSaturation(0.9f);
  drago->setBias(0.7f);
  reinhard->setIntensity(-0.2f);
  reinhard->setLightAdaptation(0.65f);
  reinhard->setColorAdaptation(0.3f);
  mantiuk->setScale(0.8f);
  mantiuk->setSaturation(0.75f);
  settings.insert(settings.end(), {linear->getGamma(), drago->getSaturation(), drago->getBias(),
                                   reinhard->getIntensity(), reinhard->getLightAdaptation(), reinhard->getColorAdaptation(),
                                   mantiuk->getScale(), mantiuk->getSaturation()});
  numbers(f, "photo/toneSettings", settings);
  auto map = [&](const Ptr<Tonemap> &mapper, const std::string &name) {
    Mat result;
    mapper->process(hdr, result);
    CV_Assert(checkRange(result));
    f.write("photo/" + name, result);
  };
  map(linear, "linear");
  map(drago, "drago");
  map(reinhard, "reinhard");
  map(mantiuk, "mantiuk");
}

void alignment(Fixtures &f, const Mat &image) {
  auto align = createAlignMTB();
  std::vector<double> settings{double(align->getMaxBits()), double(align->getExcludeRange()), double(align->getCut())};
  align->setMaxBits(3);
  align->setExcludeRange(2);
  align->setCut(false);
  Mat shifted, gray, moved, tb, eb;
  align->shiftMat(image, shifted, {2, -1});
  f.write("photo/shifted", shifted);
  cvtColor(image, gray, COLOR_RGB2GRAY);
  cvtColor(shifted, moved, COLOR_RGB2GRAY);
  f.write("photo/pivot", gray);
  f.write("photo/moved", moved);
  const auto delta = align->calculateShift(gray, moved);
  align->computeBitmaps(gray, tb, eb);
  f.write("photo/threshold", tb);
  f.write("photo/exclusion", eb);
  settings.insert(settings.end(), {double(align->getMaxBits()), double(align->getExcludeRange()), double(align->getCut()),
                                   double(delta.x), double(delta.y)});
  numbers(f, "photo/alignSettings", settings);
  const std::vector<Mat> inputs{shifted, image};
  std::vector<Mat> plain, timed;
  align->process(inputs, plain);
  align->process(inputs, timed, Mat_<float>({2, 1}, {1, 2}), Mat());
  CV_Assert(plain.size() == inputs.size() && timed.size() == inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    CV_Assert(norm(plain[i], timed[i], NORM_INF) == 0);
    f.write("photo/aligned" + std::to_string(i), plain[i]);
  }
}

void exposures(Fixtures &f) {
  // Include all 256 levels in every channel. Robertson divides by the
  // population at each level, then normalizes at 128.
  Mat ramp(16, 16, CV_8UC3);
  for (int i = 0; i < 256; ++i)
    ramp.at<Vec3b>(i) = Vec3b(i, (i * 17 + 9) % 256, 255 - i);
  const Mat times = Mat_<float>({3, 1}, {0.25f, 0.5f, 1});
  f.write("photo/times", times);
  std::vector<Mat> frames, grayscale;
  for (int i = 0; i < 3; ++i) {
    Mat image, plane;
    ramp.convertTo(image, CV_8U, times.at<float>(i));
    // Reserve 0 for true black. The endpoint weight is the difference of two
    // nearly equal floats and can round to zero on just one architecture.
    for (size_t j = 0; j < ramp.total() * ramp.channels(); ++j)
      if (ramp.data[j] && !image.data[j]) image.data[j] = 1;
    frames.push_back(image);
    extractChannel(image, plane, 0);
    grayscale.push_back(plane);
    f.write("photo/exposure" + std::to_string(i), image);
  }

  auto debevec = createCalibrateDebevec(24, 7, true);
  auto robertson = createCalibrateRobertson();
  auto mertens = createMergeMertens(1.2f, 0.8f, 0.25f);
  auto settings = [&] {
    return std::vector<double>{double(debevec->getSamples()), debevec->getLambda(), double(debevec->getRandom()),
                                double(robertson->getMaxIter()), robertson->getThreshold(), mertens->getContrastWeight(),
                                mertens->getSaturationWeight(), mertens->getExposureWeight()};
  };
  numbers(f, "photo/exposureDefaults", settings());
  debevec->setSamples(64);
  debevec->setLambda(5);
  debevec->setRandom(false);
  robertson->setMaxIter(3);
  robertson->setThreshold(0.002f);
  mertens->setContrastWeight(0.7f);
  mertens->setSaturationWeight(1.1f);
  mertens->setExposureWeight(0.4f);
  numbers(f, "photo/exposureSettings", settings());

  Mat curve, response, out;
  debevec->process(grayscale, curve, times);
  CV_Assert(checkRange(curve));
  f.write("photo/debevecCurve", curve);
  robertson->process(frames, response, times);
  CV_Assert(checkRange(response) && checkRange(robertson->getRadiance()));
  f.write("photo/robertsonCurve", response);
  f.write("photo/radiance", robertson->getRadiance());
  auto logMerge = createMergeDebevec();
  logMerge->process(frames, out, times);
  f.write("photo/logMerge", out);
  logMerge->process(grayscale, out, times, curve);
  f.write("photo/logCurveMerge", out);
  auto irradiance = createMergeRobertson();
  irradiance->process(frames, out, times);
  f.write("photo/linearMerge", out);
  irradiance->process(frames, out, times, response);
  f.write("photo/linearCurveMerge", out);
  // Two terms make the sum independent of worker scheduling.
  mertens->process(std::vector<Mat>{frames[0], frames[2]}, out);
  f.write("photo/fusion", out);
  // Fusion has the exposure arguments of the other merges and ignores them.
  Mat same;
  mertens->process(std::vector<Mat>{frames[0], frames[2]}, same, Mat_<double>({2, 1}, {0.25, 1}), Mat());
  CV_Assert(norm(out, same, NORM_INF) == 0);
}

}  // namespace

void photoHDR(Fixtures &f) {
  tonemaps(f);
  alignment(f, f.scene(Rect(6, 5, 24, 20)).clone());
  exposures(f);
}

}  // namespace generated
