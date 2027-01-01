#include "Media.hpp"
#include "MediaNetworks.hpp"

#include <opencv2/dnn.hpp>
#include <opencv2/video/detail/tracking.detail.hpp>
#include <opencv2/video/tracking.hpp>

namespace generated {

void videoTracking(Fixtures &f) {
  using namespace cv;
  TrackerMIL::Params parameters;
  numbers(f, "video/mil", {parameters.samplerInitInRadius, double(parameters.samplerInitMaxNegNum),
                            parameters.samplerSearchWinSize, parameters.samplerTrackInRadius,
                            double(parameters.samplerTrackMaxPosNum), double(parameters.samplerTrackMaxNegNum),
                            double(parameters.featureSetNumFeatures), detail::TrackerSamplerCSC::MODE_DETECT});
  // MIL chooses random Haar features. Limit the search radius to one candidate
  // so the test observes the returned box independently of those choices.
  parameters.samplerSearchWinSize = 1;
  parameters.samplerInitInRadius = 0.5f;
  auto tracker = TrackerMIL::create(parameters);
  tracker->init(f.scene, {19, 14, 18, 16});
  Rect box;
  bool found = tracker->update(f.scene, box);
  CV_Assert(found);
  numbers(f, "video/tracked", {double(found), double(box.x), double(box.y), double(box.width), double(box.height),
                                tracker->getTrackingScore()});

  TrackerDaSiamRPN::Params siam;
  TrackerNano::Params nano;
  TrackerVit::Params vit;
  text(f, "video/networks", siam.model + "," + siam.kernel_cls1 + "," + siam.kernel_r1 + "," +
                             nano.backbone + "," + nano.neckhead + "," + vit.net);
  numbers(f, "video/dnn", {double(siam.backend), double(siam.target), double(nano.backend), double(nano.target),
                            double(vit.backend), double(vit.target), vit.meanvalue[0], vit.meanvalue[1],
                            vit.meanvalue[2], vit.meanvalue[3], vit.stdvalue[0], vit.stdvalue[1],
                            vit.stdvalue[2], vit.stdvalue[3], vit.tracking_score_threshold});
  const MediaDirectory directory;
  auto save = [&](const std::string &name, const std::vector<uchar> &bytes) {
    f.write("video/" + name, Mat(bytes, true));
    const auto path = directory.file(name + ".onnx");
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    return path;
  };
  siam.model = save("siamRPN", network::siamRPN());
  siam.kernel_cls1 = save("siamClasses", network::siamKernel(10));
  siam.kernel_r1 = save("siamBoxes", network::siamKernel(20));
  nano.backbone = save("nanoBackbone", network::nanoBackbone());
  nano.neckhead = save("nanoHead", network::nanoHead());
  vit.net = save("network", network::tracking());

  Mat frame(64, 80, CV_8UC3, Scalar(49, 56, 85));
  frame(Rect(29, 31, 9, 10)).setTo(Scalar(120, 146, 183));
  f.write("video/target", frame);
  auto predict = [&](const Ptr<Tracker> &model, int count) {
    std::vector<double> values;
    model->init(frame, Rect(20, 17, 26, 22));
    for (int i = 0; i < count; ++i) {
      Rect prediction;
      const bool tracked = model->update(frame, prediction);
      values.insert(values.end(), {double(tracked), double(prediction.x), double(prediction.y),
                                    double(prediction.width), double(prediction.height), model->getTrackingScore()});
    }
    return values;
  };

  const auto proposals = predict(TrackerDaSiamRPN::create(siam), 2);
  const auto boxes = predict(TrackerNano::create(nano), 2);
  numbers(f, "video/siam", proposals);
  numbers(f, "video/nano", boxes);
  vit.meanvalue = Scalar(0.35, 0.5, 0.6);
  vit.stdvalue = Scalar(0.25, 0.375, 0.5);
  std::vector<double> predictions;
  for (float threshold : {0.25f, 0.98f}) {
    vit.tracking_score_threshold = threshold;
    const auto result = predict(TrackerVit::create(vit), 1);
    const auto loaded = TrackerVit::create(dnn::readNetFromONNX(network::tracking()), vit.meanvalue,
                                            vit.stdvalue, threshold);
    CV_Assert(predict(loaded, 1) == result);
    predictions.insert(predictions.end(), result.begin(), result.end());
  }
  numbers(f, "video/predictions", predictions);

  // The three preloaded-network overloads bypass filename handling.
  const auto rpn = TrackerDaSiamRPN::create(dnn::readNetFromONNX(network::siamRPN()),
                                           dnn::readNetFromONNX(network::siamKernel(10)),
                                           dnn::readNetFromONNX(network::siamKernel(20)));
  const auto small = TrackerNano::create(dnn::readNetFromONNX(network::nanoBackbone()),
                                         dnn::readNetFromONNX(network::nanoHead()));
  CV_Assert(predict(rpn, 2) == proposals && predict(small, 2) == boxes);
  const auto preloaded = TrackerVit::create(dnn::readNetFromONNX(network::tracking()));
  numbers(f, "video/preloaded", predict(preloaded, 1));
}

}  // namespace generated
