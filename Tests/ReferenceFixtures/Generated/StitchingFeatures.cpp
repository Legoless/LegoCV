#include "Media.hpp"
#include "MediaNetworks.hpp"

#include <algorithm>
#include <numeric>
#include <tuple>
#include <opencv2/features.hpp>
#include <opencv2/stitching/detail/matchers.hpp>
#include <opencv2/stitching/detail/motion_estimators.hpp>

namespace generated {
namespace {

using namespace cv;
using namespace cv::detail;

void features(Fixtures &f, const std::string &name, ImageFeatures &image) {
  std::vector<double> fields{double(image.img_idx), double(image.img_size.width), double(image.img_size.height)};
  const auto keys = image.getKeypoints();
  CV_Assert(!image.descriptors.empty() && image.descriptors.rows == int(keys.size()));
  const Mat descriptors = image.descriptors.getMat(ACCESS_READ);
  Mat ordered(descriptors.size(), descriptors.type());
  // ORB returns the same set in a different order with libc++ and libstdc++.
  std::vector<int> order(keys.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return std::tie(keys[a].pt.y, keys[a].pt.x) < std::tie(keys[b].pt.y, keys[b].pt.x);
  });
  for (int i = 0; i < descriptors.rows; ++i) {
    const auto &key = keys[order[i]];
    fields.insert(fields.end(), {key.pt.x, key.pt.y, key.size, key.angle, key.response, double(key.octave), double(key.class_id)});
    descriptors.row(order[i]).copyTo(ordered.row(i));
  }
  numbers(f, "stitching/" + name, fields);
  f.write("stitching/" + name + "Descriptors", ordered);
}

void detect(Fixtures &f) {
  auto orb = ORB::create(12, 1.2f, 1);
  ImageFeatures single{};
  computeImageFeatures(orb, f.corners, single);
  features(f, "single", single);
  Mat mask = Mat::zeros(f.corners.size(), CV_8U);
  mask.colRange(0, 90).setTo(255);
  ImageFeatures masked{};
  computeImageFeatures(orb, f.corners, masked, mask);
  for (const auto &key : masked.keypoints) CV_Assert(key.pt.x < 90);
  features(f, "masked", masked);
  const auto left = f.corners.colRange(0, 130).clone();
  const auto right = f.corners.colRange(70, 200).clone();
  std::vector<ImageFeatures> pair;
  computeImageFeatures(orb, std::vector<Mat>{left, right}, pair);
  CV_Assert(pair.size() == 2);
  features(f, "left", pair[0]);
  features(f, "right", pair[1]);
}

// Give each point a unique, exactly representable descriptor. The two
// connected images have a translation of (-5, 2). The middle image is masked.
ImageFeatures grid(int index, float dx, float dy) {
  ImageFeatures image{};
  image.img_idx = index;
  image.img_size = Size(80, 60);
  Mat codes = Mat::eye(12, 12, CV_32F);
  for (int i = 0; i < 12; ++i) {
    image.keypoints.emplace_back(12.f + 15 * (i % 4) + dx, 9.f + 14 * (i / 4) + dy, 3.f, -1, 0.5f, 1, i);
    codes.at<float>(i, i) = float(i + 1);
  }
  codes.copyTo(image.descriptors);
  return image;
}

// Descriptors with `width` bytes. The second set differs by one bit in each row. FLANN reads 16 bytes
// at a time on arm64. Zeros at the end of each row give the distances that x86_64 has without them.
std::pair<ImageFeatures, ImageFeatures> binary(int width) {
  auto first = grid(0, 0, 0), second = grid(2, -5, 2);
  Mat codes = Mat::zeros(12, (width + 15) / 16 * 16, CV_8U);
  for (int row = 0; row < 12; ++row) {
    codes.at<uchar>(row, row % width) = uchar(1 << row % 8 | 1 << (row + 3) % 8);
    codes.at<uchar>(row, (row + 1) % width) = uchar(1 << (row + 5 + row / 8) % 8);
  }
  first.descriptors.release();
  second.descriptors.release();
  codes.copyTo(first.descriptors);
  for (int row = 0; row < 12; ++row) codes.at<uchar>(row, row % width) ^= uchar(1 << (row + 6) % 8);
  codes.copyTo(second.descriptors);
  return {first, second};
}

void matrix(std::vector<double> &fields, const Mat &m) {
  fields.insert(fields.end(), {double(m.rows), double(m.cols), double(m.depth() == CV_64F)});
  if (m.empty()) return;
  CV_Assert(m.channels() == 1 && (m.depth() == CV_64F || m.depth() == CV_32F));
  Mat values;
  m.convertTo(values, CV_64F);
  fields.insert(fields.end(), values.ptr<double>(), values.ptr<double>() + values.total());
}

void matches(Fixtures &f, const std::string &name, std::vector<MatchesInfo> pairs) {
  std::vector<double> fields{double(pairs.size())};
  for (auto &pair : pairs) {
    fields.insert(fields.end(), {double(pair.src_img_idx), double(pair.dst_img_idx), double(pair.num_inliers),
                                  pair.confidence, double(pair.matches.size()), double(pair.inliers_mask.size())});
    for (const auto &match : pair.getMatches())
      fields.insert(fields.end(), {double(match.queryIdx), double(match.trainIdx), double(match.imgIdx), match.distance});
    const auto flags = pair.getInliers();
    fields.insert(fields.end(), flags.begin(), flags.end());
    matrix(fields, pair.H);
  }
  numbers(f, "stitching/" + name, fields);
}

void estimate(Fixtures &f, const std::string &name, const Ptr<Estimator> &estimator,
              const std::vector<ImageFeatures> &images, const std::vector<MatchesInfo> &pairs,
              std::vector<CameraParams> cameras) {
  const bool ok = (*estimator)(images, pairs, cameras);
  CV_Assert(ok && cameras.size() == images.size());
  std::vector<double> fields{double(ok), double(cameras.size())};
  for (const auto &camera : cameras) {
    fields.insert(fields.end(), {camera.focal, camera.aspect, camera.ppx, camera.ppy});
    matrix(fields, camera.R);
    matrix(fields, camera.t);
  }
  numbers(f, "stitching/" + name, fields);
}

void estimators(Fixtures &f, const std::vector<ImageFeatures> &images, const std::vector<MatchesInfo> &pairs) {
  std::vector<CameraParams> cameras(2);
  for (auto &camera : cameras) {
    camera.focal = 80;
    camera.ppx = 40;
    camera.ppy = 30;
  }
  estimate(f, "homographyCameras", makePtr<HomographyBasedEstimator>(true), images, pairs, cameras);
  estimate(f, "affineCameras", makePtr<AffineBasedEstimator>(), images, pairs, {});
  for (auto &camera : cameras) camera.R.convertTo(camera.R, CV_32F);
  const Mat mask = Mat_<uchar>({3, 3}, {1, 0, 1, 0, 1, 0, 0, 0, 0});
  f.write("stitching/refine", mask);
  auto adjust = [&](const Ptr<BundleAdjusterBase> &adjuster, const std::string &name) {
    adjuster->setRefinementMask(mask);
    adjuster->setConfThresh(0.5);
    adjuster->setTermCriteria(TermCriteria(TermCriteria::COUNT | TermCriteria::EPS, 3, 1e-6));
    const auto criteria = adjuster->termCriteria();
    CV_Assert(norm(adjuster->refinementMask(), mask, NORM_INF) == 0);
    CV_Assert(adjuster->confThresh() == 0.5 && criteria.maxCount == 3 && criteria.epsilon == 1e-6);
    estimate(f, name, adjuster, images, pairs, cameras);
  };
  adjust(makePtr<NoBundleAdjuster>(), "noAdjustment");
  adjust(makePtr<BundleAdjusterAffine>(), "adjustAffine");
  adjust(makePtr<BundleAdjusterAffinePartial>(), "adjustPartial");
  adjust(makePtr<BundleAdjusterReproj>(), "adjustReproj");
  adjust(makePtr<BundleAdjusterRay>(), "adjustRay");
}

}  // namespace

void stitchingFeatures(Fixtures &f) {
  CameraParams camera;
  ImageFeatures image{};
  MatchesInfo pair;
  f.write("stitching/identity", camera.R);
  f.write("stitching/zero", camera.t);
  numbers(f, "stitching/valueDefaults", {
      camera.focal, camera.aspect, camera.ppx, camera.ppy, double(image.img_idx),
      double(image.img_size.width), double(image.img_size.height), double(image.keypoints.size()),
      double(image.descriptors.empty()), double(pair.src_img_idx), double(pair.dst_img_idx),
      double(pair.matches.size()), double(pair.inliers_mask.size()), double(pair.num_inliers),
      double(pair.H.empty()), pair.confidence});
  detect(f);
  auto a = grid(0, 0, 0), b = grid(2, -5, 2);
  std::vector<ImageFeatures> images{a, grid(1, 2, 5), b};
  features(f, "grid0", a);
  features(f, "grid2", b);
  auto ordinary = makePtr<BestOf2NearestMatcher>(false, 0.4f, 5, 7);
  auto factory = BestOf2NearestMatcher::create();
  auto range = makePtr<BestOf2NearestRangeMatcher>(1);
  auto affine = makePtr<AffineBestOf2NearestMatcher>(true);
  const auto graph = network::matching();
  f.write("stitching/network", Mat(graph, true));
  auto neural = makePtr<LightGlueFeaturesMatcher>(LightGlueMatcher::create(graph));
  numbers(f, "stitching/matcherThreads", {double(ordinary->isThreadSafe()), double(factory->isThreadSafe()),
          double(range->isThreadSafe()), double(affine->isThreadSafe()), double(neural->isThreadSafe())});
  setRNGSeed(731);
  MatchesInfo ab, linear, empty;
  (*ordinary)(a, b, ab);
  (*affine)(a, b, linear);
  ImageFeatures blank{};
  blank.img_idx = 9;
  (*neural)(a, blank, empty);
  CV_Assert(ab.matches.size() == 12 && linear.num_inliers == 12);
  matches(f, "matched", {ab, linear, empty, MatchesInfo()});
  auto loose = makePtr<AffineBestOf2NearestMatcher>(true, false, 0.4f);
  for (int width : {2, 20, 32, 61}) {
    const auto [first, second] = binary(width);
    std::vector<MatchesInfo> pairs(2), all;
    setRNGSeed(731);
    (*ordinary)(first, second, pairs[0]);
    (*loose)(first, second, pairs[1]);
    (*ordinary)({first, second}, all);
    pairs.push_back(all[1]);
    CV_Assert(pairs[0].matches.size() == 12);
    for (const auto &match : pairs[0].matches) CV_Assert(match.queryIdx == match.trainIdx && match.distance == 1);
    matches(f, "binary" + std::to_string(width), pairs);
  }
  MatchesInfo unmatched;
  (*ordinary)(blank, blank, unmatched);
  matches(f, "unmatched", {unmatched});

  // The graph maps the first descriptor array to match indices and the
  // second to scores. Thresholds should leave three, two and one pair.
  auto query = a, train = b;
  query.keypoints.resize(3);
  train.keypoints.resize(3);
  Mat from = Mat_<float>({3, 2}, {0, 2, 1, 1, 2, 0});
  Mat to = Mat_<float>({3, 2}, {0.875f, 0, 0.25f, 0, 0.625f, 0});
  from.copyTo(query.descriptors);
  to.copyTo(train.descriptors);
  std::vector<MatchesInfo> filtered;
  for (float threshold : {0.f, 0.6f, 0.8f}) {
    neural->setScoreThreshold(threshold);
    filtered.emplace_back();
    (*neural)(query, train, filtered.back());
    CV_Assert(filtered.back().matches.size() == 4 - filtered.size());
  }
  matches(f, "filtered", filtered);
  std::vector<MatchesInfo> pairs;
  UMat mask = UMat::zeros(3, 3, CV_8U);
  mask.getMat(ACCESS_WRITE).at<uchar>(0, 2) = 255;
  (*factory)(images, pairs, mask);
  matches(f, "pairs", pairs);
  std::vector<String> paths{"left.png", "outlier.png", "right.png"};
  text(f, "stitching/graph", matchesGraphAsString(paths, pairs, 0.5f));
  // The range matcher resizes its output without clearing untouched pairs.
  // Use fresh storage, as the Swift returning form does.
  std::vector<MatchesInfo> adjacent;
  (*range)(images, adjacent);
  matches(f, "range", adjacent);
  const auto indices = leaveBiggestComponent(images, pairs, 0.5f);
  CV_Assert(images.size() == 2 && pairs.size() == 4 && indices.size() == 2);
  numbers(f, "stitching/indices", {double(indices[0]), double(indices[1])});
  matches(f, "component", pairs);
  estimators(f, images, pairs);
  ordinary->collectGarbage();
}

}  // namespace generated
