#include "Media.hpp"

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
  const auto network = mediaNetwork();
  f.write("video/network", Mat(network, true));
  const MediaDirectory directory;
  const auto path = directory.file("unit.onnx");
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char *>(network.data()), network.size());
  siam.model = siam.kernel_cls1 = siam.kernel_r1 = path;
  nano.backbone = nano.neckhead = path;
  vit.net = path;
  CV_Assert(TrackerDaSiamRPN::create(siam) && TrackerNano::create(nano) && TrackerVit::create(vit));
}

}  // namespace generated
