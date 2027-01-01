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
  const auto graph = network::tracking();
  f.write("video/network", Mat(graph, true));
  const MediaDirectory directory;
  const auto path = directory.file("unit.onnx");
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char *>(graph.data()), graph.size());
  siam.model = siam.kernel_cls1 = siam.kernel_r1 = path;
  nano.backbone = nano.neckhead = path;
  vit.net = path;
  CV_Assert(TrackerDaSiamRPN::create(siam) && TrackerNano::create(nano) && TrackerVit::create(vit));

  Mat frame(64, 80, CV_8UC3, Scalar(49, 56, 85));
  frame(Rect(29, 31, 9, 10)).setTo(Scalar(120, 146, 183));
  f.write("video/target", frame);
  vit.meanvalue = Scalar(0.35, 0.5, 0.6);
  vit.stdvalue = Scalar(0.25, 0.375, 0.5);
  std::vector<double> predictions;
  for (float threshold : {0.25f, 0.98f}) {
    vit.tracking_score_threshold = threshold;
    const auto model = TrackerVit::create(vit);
    model->init(frame, Rect(20, 17, 26, 22));
    Rect prediction;
    const bool tracked = model->update(frame, prediction);
    predictions.insert(predictions.end(), {double(tracked), double(prediction.x), double(prediction.y),
                       double(prediction.width), double(prediction.height), model->getTrackingScore()});
  }
  numbers(f, "video/predictions", predictions);

  // The three preloaded-network overloads bypass filename handling.
  const auto net = dnn::readNetFromONNX(graph);
  CV_Assert(TrackerDaSiamRPN::create(net, net, net) && TrackerNano::create(net, net));
  auto preloaded = TrackerVit::create(net);
  preloaded->init(frame, Rect(20, 17, 26, 22));
  Rect region;
  const bool tracked = preloaded->update(frame, region);
  numbers(f, "video/preloaded", {double(tracked), double(region.x), double(region.y),
                                 double(region.width), double(region.height), preloaded->getTrackingScore()});
}

}  // namespace generated
