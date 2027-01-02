#include "Media.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/video/background_segm.hpp>
#include <opencv2/video/tracking.hpp>

namespace generated {
namespace {

using namespace cv;

void subtractors(Fixtures &f) {
  auto mog = createBackgroundSubtractorMOG2(29, 13.5, false);
  auto knn = createBackgroundSubtractorKNN(17, 211, false);
  auto settings = [&] {
    return std::vector<double>{
        double(mog->getHistory()), double(mog->getNMixtures()), mog->getBackgroundRatio(), mog->getVarThreshold(),
        mog->getVarThresholdGen(), mog->getVarInit(), mog->getVarMin(), mog->getVarMax(),
        mog->getComplexityReductionThreshold(), double(mog->getDetectShadows()), double(mog->getShadowValue()),
        mog->getShadowThreshold(), double(knn->getHistory()), double(knn->getNSamples()), knn->getDist2Threshold(),
        double(knn->getkNNSamples()), double(knn->getDetectShadows()), double(knn->getShadowValue()),
        knn->getShadowThreshold()};
  };
  numbers(f, "video/backgroundInitial", settings());
  mog->setHistory(23);
  mog->setNMixtures(3);
  mog->setBackgroundRatio(0.75);
  mog->setVarThreshold(10);
  mog->setVarThresholdGen(6);
  mog->setVarInit(13);
  mog->setVarMin(3);
  mog->setVarMax(55);
  mog->setComplexityReductionThreshold(0.125);
  mog->setDetectShadows(true);
  mog->setShadowValue(83);
  mog->setShadowThreshold(0.625);
  knn->setHistory(19);
  knn->setNSamples(4);
  knn->setDist2Threshold(160);
  knn->setkNNSamples(1);
  knn->setDetectShadows(true);
  knn->setShadowValue(63);
  knn->setShadowThreshold(0.375);
  numbers(f, "video/backgroundSettings", settings());

  const Mat input = f.scene(Rect(5, 3, 8, 8)).clone();
  Mat changed = input.clone(), known = Mat::zeros(input.size(), CV_8U);
  changed(Rect(2, 1, 3, 4)).setTo(Scalar(218, 35, 101));
  known(Rect(1, 6, 4, 1)).setTo(255);
  f.write("video/changed", changed);
  f.write("video/known", known);
  auto apply = [&](const Ptr<BackgroundSubtractor> &model, const std::string &name) {
    Mat mask, background;
    for (int i = 0; i < 4; ++i) {
      // A fixed half-rate gives KNN a one-frame refresh interval at every scale.
      if (i == 0) model->apply(input, mask, 0.5);
      else model->apply(input, noArray(), mask, 0.5);
      f.write("video/" + name + std::to_string(i), mask);
    }
    model->apply(changed, known, mask, 0.5);
    model->getBackgroundImage(background);
    f.write("video/" + name + "Foreground", mask);
    f.write("video/" + name + "Background", background);
  };
  apply(mog, "mog");
  apply(knn, "knn");
}

void kalman(Fixtures &f) {
  KalmanFilter empty;
  CV_Assert(empty.statePre.empty() && empty.statePost.empty());
  KalmanFilter filter(2, 1, 1, CV_64F);
  filter.statePre = Mat_<double>({2, 1}, {6, -1});
  filter.statePost = Mat_<double>({2, 1}, {3, 2});
  filter.transitionMatrix = Mat_<double>({2, 2}, {1, 0.5, 0, 1});
  filter.controlMatrix = Mat_<double>({2, 1}, {0.125, 0.5});
  filter.measurementMatrix = Mat_<double>({1, 2}, {1, -0.5});
  filter.processNoiseCov = Mat_<double>({2, 2}, {0.25, 0, 0, 0.5});
  filter.measurementNoiseCov = Mat_<double>({1, 1}, {0.75});
  filter.errorCovPre = Mat_<double>({2, 2}, {4, 2, 2, 4});
  filter.gain = Mat_<double>({2, 1}, {1, 0.5});
  filter.errorCovPost = Mat_<double>({2, 2}, {2, 0.25, 0.25, 1});
  f.write("video/pre", filter.statePre);
  f.write("video/post", filter.statePost);
  f.write("video/transition", filter.transitionMatrix);
  f.write("video/control", filter.controlMatrix);
  f.write("video/measurement", filter.measurementMatrix);
  f.write("video/processNoise", filter.processNoiseCov);
  f.write("video/measurementNoise", filter.measurementNoiseCov);
  f.write("video/preError", filter.errorCovPre);
  f.write("video/initialGain", filter.gain);
  f.write("video/postError", filter.errorCovPost);
  f.write("video/prediction", filter.predict(Mat_<double>({1, 1}, {-2})));
  f.write("video/predictedError", filter.errorCovPre);
  f.write("video/correction", filter.correct(Mat_<double>({1, 1}, {5})));
  f.write("video/correctedError", filter.errorCovPost);
  f.write("video/gain", filter.gain);
}

void windows(Fixtures &f) {
  Mat probability = Mat::zeros(24, 32, CV_8U);
  ellipse(probability, Point(18, 12), Size(7, 3), 24, 0, 360, Scalar(194), FILLED);
  rectangle(probability, Rect(16, 11, 3, 4), Scalar(242), FILLED);
  f.write("video/probability", probability);
  Rect first(8, 4, 14, 11), second = first;
  const TermCriteria criteria(TermCriteria::COUNT | TermCriteria::EPS, 12, 0.5);
  const int count = meanShift(probability, first, criteria);
  const RotatedRect box = CamShift(probability, second, criteria);
  numbers(f, "video/windows", {double(count), double(first.x), double(first.y), double(first.width), double(first.height),
                                double(second.x), double(second.y), double(second.width), double(second.height),
                                box.center.x, box.center.y, box.size.width, box.size.height, box.angle});
}

}  // namespace

void videoState(Fixtures &f) {
  subtractors(f);
  kalman(f);
  windows(f);
}

}  // namespace generated
