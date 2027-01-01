#include "Media.hpp"

#include <opencv2/stitching/detail/blenders.hpp>
#include <opencv2/stitching/detail/exposure_compensate.hpp>
#include <opencv2/stitching/detail/motion_estimators.hpp>
#include <opencv2/stitching/detail/seam_finders.hpp>
#include <opencv2/stitching/detail/timelapsers.hpp>

namespace generated {
namespace {

using namespace cv;
using namespace cv::detail;

struct Tiles {
  std::vector<Point> corners{{-3, 1}, {3, 3}};
  std::vector<Mat> images, masks;

  explicit Tiles(Fixtures &f) {
    images = {f.scene(Rect(5, 6, 14, 12)).clone(), f.scene(Rect(11, 8, 14, 12)).clone()};
    images[1].convertTo(images[1], CV_8U, 0.75, 4);
    for (int i = 0; i < 2; ++i) {
      Mat mask(images[i].size(), CV_8U, Scalar(255));
      mask.col(i ? 13 : 0).setTo(0);
      mask.row(i ? 11 : 0).setTo(0);
      masks.push_back(mask);
      f.write("stitching/tile" + std::to_string(i), images[i]);
      f.write("stitching/mask" + std::to_string(i), mask);
    }
  }
};

std::vector<UMat> copy(const std::vector<Mat> &images, int depth = -1) {
  std::vector<UMat> result(images.size());
  for (size_t i = 0; i < images.size(); ++i) images[i].convertTo(result[i], depth);
  return result;
}

void weightsAndBlenders(Fixtures &f, const Tiles &tiles) {
  auto feather = makePtr<FeatherBlender>();
  auto bands = makePtr<MultiBandBlender>(false, 3, CV_32F);
  const float sharpness = feather->sharpness();
  const int count = bands->numBands();
  feather->setSharpness(0.25f);
  bands->setNumBands(2);
  std::vector<UMat> maps;
  const auto bounds = feather->createWeightMaps(copy(tiles.masks), tiles.corners, maps);
  numbers(f, "stitching/weights", {sharpness, double(count), feather->sharpness(), double(bands->numBands()),
                                   double(bounds.x), double(bounds.y), double(bounds.width), double(bounds.height)});
  CV_Assert(maps.size() == 2);
  for (size_t i = 0; i < maps.size(); ++i)
    f.write("stitching/weights" + std::to_string(i), maps[i].getMat(ACCESS_READ));

  Mat weight;
  createWeightMap(tiles.masks[0], 0.25f, weight);
  f.write("stitching/weight", weight);
  Mat normalized(weight.size(), CV_16SC3, Scalar(25, 16, -9));
  normalized.setTo(0, tiles.masks[0] == 0);
  f.write("stitching/weighted", normalized);
  normalizeUsingWeightMap(weight, normalized);
  f.write("stitching/normalized", normalized);

  auto blend = [&](const Ptr<Blender> &blender, const std::string &name, bool useBounds) {
    if (useBounds)
      blender->prepare(bounds);
    else
      blender->prepare(tiles.corners, {tiles.images[0].size(), tiles.images[1].size()});
    for (int i = 0; i < 2; ++i) {
      Mat input;
      tiles.images[i].convertTo(input, CV_16S);
      blender->feed(input, tiles.masks[i], tiles.corners[i]);
    }
    Mat image, mask;
    blender->blend(image, mask);
    f.write("stitching/" + name, image);
    f.write("stitching/" + name + "Mask", mask);
  };
  blend(Blender::createDefault(Blender::NO), "simple", false);
  blend(feather, "feather", true);
  blend(bands, "bands", false);
}

void seams(Fixtures &f, const Tiles &tiles) {
  const auto images = copy(tiles.images, CV_32F);
  auto find = [&](const Ptr<SeamFinder> &finder, const std::string &name) {
    auto masks = copy(tiles.masks);
    finder->find(images, tiles.corners, masks);
    CV_Assert(masks.size() == 2);
    for (int i = 0; i < 2; ++i)
      f.write("stitching/" + name + std::to_string(i), masks[i].getMat(ACCESS_READ));
  };
  auto unchanged = copy(tiles.masks);
  SeamFinder::createDefault(SeamFinder::NO)->find(images, tiles.corners, unchanged);
  for (size_t i = 0; i < unchanged.size(); ++i)
    CV_Assert(norm(unchanged[i].getMat(ACCESS_READ), tiles.masks[i], NORM_INF) == 0);
  find(SeamFinder::createDefault(SeamFinder::VORONOI_SEAM), "voronoi");
  find(SeamFinder::createDefault(SeamFinder::DP_SEAM), "defaultDp");
  auto dp = makePtr<DpSeamFinder>("COLOR");
  dp->setCostFunction("COLOR_GRAD");
  find(dp, "gradient");
  auto color = makePtr<DpSeamFinder>(DpSeamFinder::COLOR_GRAD);
  color->setCostFunction(DpSeamFinder::COLOR);
  find(color, "color");
  find(makePtr<GraphCutSeamFinder>("COST_COLOR", 8000.f, 550.f), "cut");
  find(makePtr<GraphCutSeamFinder>(GraphCutSeamFinderBase::COST_COLOR_GRAD), "cutGradient");
}

void compensation(Fixtures &f, const Tiles &tiles) {
  auto none = ExposureCompensator::createDefault(ExposureCompensator::NO);
  none->feed(tiles.corners, copy(tiles.images), copy(tiles.masks));
  std::vector<Mat> empty;
  none->getMatGains(empty);
  CV_Assert(empty.empty());
  Mat unchanged = tiles.images[0].clone();
  none->apply(0, tiles.corners[0], unchanged, tiles.masks[0]);
  CV_Assert(norm(unchanged, tiles.images[0], NORM_INF) == 0);
  auto scalar = makePtr<GainCompensator>(2);
  auto channels = makePtr<ChannelsCompensator>();
  auto blocks = makePtr<BlocksGainCompensator>(7, 6, 2);
  auto multi = makePtr<BlocksChannelsCompensator>(7, 6);
  auto settings = [&] {
    const auto size = blocks->getBlockSize();
    return std::vector<double>{
        double(scalar->getNrFeeds()), scalar->getSimilarityThreshold(), double(channels->getNrFeeds()),
        channels->getSimilarityThreshold(), double(blocks->getNrFeeds()), blocks->getSimilarityThreshold(),
        double(size.width), double(size.height), double(blocks->getNrGainsFilteringIterations()),
        double(scalar->getUpdateGain())};
  };
  numbers(f, "stitching/initialGains", settings());
  scalar->setNrFeeds(3);
  scalar->setSimilarityThreshold(0.9);
  channels->setNrFeeds(2);
  channels->setSimilarityThreshold(0.75);
  blocks->setNrFeeds(1);
  blocks->setSimilarityThreshold(0.8);
  blocks->setBlockSize(6, 5);
  multi->setBlockSize(Size(5, 6));
  blocks->setNrGainsFilteringIterations(1);
  auto apply = [&](const Ptr<ExposureCompensator> &compensator, int type, const std::string &name) {
    compensator->feed(tiles.corners, copy(tiles.images), copy(tiles.masks));
    compensator->setUpdateGain(false);
    std::vector<Mat> gains;
    compensator->getMatGains(gains);
    CV_Assert(gains.size() == 2);
    auto restored = ExposureCompensator::createDefault(type);
    restored->setMatGains(gains);
    for (int i = 0; i < 2; ++i) {
      const auto prefix = "stitching/" + name + std::to_string(i);
      f.write(prefix + "Gain", gains[i]);
      Mat image = tiles.images[i].clone(), other = image.clone();
      compensator->apply(i, tiles.corners[i], image, tiles.masks[i]);
      restored->apply(i, tiles.corners[i], other, tiles.masks[i]);
      CV_Assert(norm(image, other, NORM_INF) == 0);
      f.write(prefix + "Adjusted", image);
    }
  };
  apply(scalar, ExposureCompensator::GAIN, "scalar");
  apply(channels, ExposureCompensator::CHANNELS, "channels");
  apply(blocks, ExposureCompensator::GAIN_BLOCKS, "blocks");
  apply(multi, ExposureCompensator::CHANNELS_BLOCKS, "multi");
  numbers(f, "stitching/gains", settings());
  const auto extra = BlocksGainCompensator(4, 3).getBlockSize();
  const auto size = multi->getBlockSize();
  numbers(f, "stitching/blockSizes", {double(extra.width), double(extra.height), double(size.width),
                                      double(size.height), double(GainCompensator().getNrFeeds())});
}

}  // namespace

void stitchingBlend(Fixtures &f) {
  Tiles tiles(f);
  weightsAndBlenders(f, tiles);
  seams(f, tiles);
  compensation(f, tiles);
  numbers(f, "stitching/options", {Blender::MULTI_BAND, ExposureCompensator::CHANNELS_BLOCKS,
          WAVE_CORRECT_HORIZ, SeamFinder::VORONOI_SEAM, DpSeamFinder::COLOR_GRAD,
          GraphCutSeamFinderBase::COST_COLOR, Timelapser::CROP});
}

}  // namespace generated
