#include "Checks.hpp"
#include "../Generated/Media.hpp"

#include <numeric>
#include <tuple>

#include <opencv2/features.hpp>
#include <opencv2/imgproc.hpp>

namespace generated {

// Keep each row and its keypoint together even when workers finish in another order.
void featureRows(Fixtures &f, const std::string &name, const std::vector<cv::KeyPoint> &points,
                 const cv::Mat &descriptors, int norm) {
  CV_Assert(!points.empty() && descriptors.rows == int(points.size()));
  std::vector<size_t> order(points.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) {
    const auto &a = points[i], &b = points[j];
    return std::tie(a.class_id, a.octave, a.pt.y, a.pt.x, a.angle, a.size) <
           std::tie(b.class_id, b.octave, b.pt.y, b.pt.x, b.angle, b.size);
  });
  cv::Mat ordered(descriptors.size(), descriptors.type());
  std::vector<double> keys;
  for (int i = 0; i < ordered.rows; ++i) {
    const auto &p = points[order[i]];
    keys.insert(keys.end(), {p.pt.x, p.pt.y, p.size, p.angle, p.response, double(p.octave), double(p.class_id)});
    descriptors.row(int(order[i])).copyTo(ordered.row(i));
  }
  numbers(f, "features/" + name + "Keys", keys);
  f.write("features/" + name, ordered);
  cv::Mat reversed;
  cv::flip(ordered, reversed, 0);
  std::vector<cv::DMatch> matches;
  cv::BFMatcher(norm).match(ordered, reversed, matches);
  std::vector<double> values;
  for (const auto &m : matches)
    values.insert(values.end(), {double(m.queryIdx), double(m.trainIdx), double(m.imgIdx), m.distance});
  numbers(f, "features/" + name + "Matches", values);
}

namespace {

void detect(Fixtures &f, const std::string &name, const cv::Ptr<cv::Feature2D> &detector,
            const cv::Mat &image, const cv::Mat &mask) {
  std::vector<cv::KeyPoint> keys;
  cv::Mat descriptors;
  int norm = detector->defaultNorm();
  if (detector->descriptorSize() == 0) {
    // Detector-only algorithms use ORB for the descriptor stage.
    detector->detect(image, keys, mask);
    auto orb = cv::ORB::create(100, 1.2f, 1, 16);
    orb->compute(image, keys, descriptors);
    norm = orb->defaultNorm();
  } else {
    detector->detectAndCompute(image, mask, keys, descriptors);
  }
  featureRows(f, name, keys, descriptors, norm);
}

void orbSettings(Fixtures &f, const std::string &name, const cv::Ptr<cv::ORB> &p) {
  numbers(f, "features/" + name, {double(p->getMaxFeatures()), p->getScaleFactor(), double(p->getNLevels()),
          double(p->getEdgeThreshold()), double(p->getFirstLevel()), double(p->getWTA_K()), double(p->getScoreType()),
          double(p->getPatchSize()), double(p->getFastThreshold()), double(p->descriptorSize()),
          double(p->descriptorType() == CV_8U), double(p->defaultNorm())});
}

void siftSettings(Fixtures &f, const std::string &name, const cv::Ptr<cv::SIFT> &p) {
  numbers(f, "features/" + name, {double(p->getNFeatures()), double(p->getNOctaveLayers()), p->getContrastThreshold(),
          p->getEdgeThreshold(), p->getSigma(), double(p->descriptorSize()), double(p->descriptorType() == CV_8U),
          double(p->defaultNorm())});
}

void descriptors(Fixtures &f, const cv::Mat &mask) {
  const auto orb = cv::ORB::create(37, 1.25f, 4, 17, 1, 3, cv::ORB::FAST_SCORE, 25, 16);
  orbSettings(f, "orbFactory", orb);
  orb->setMaxFeatures(21);
  orb->setScaleFactor(1.375);
  orb->setNLevels(1);
  orb->setEdgeThreshold(19);
  orb->setFirstLevel(0);
  orb->setWTA_K(4);
  orb->setScoreType(cv::ORB::HARRIS_SCORE);
  orb->setPatchSize(31);
  orb->setFastThreshold(15);
  orbSettings(f, "orbSettings", orb);
  detect(f, "orbMasked", orb, f.corners, mask);

  std::vector<cv::Mat> images{f.corners, f.corners}, masks{mask, cv::Mat()}, rows;
  std::vector<std::vector<cv::KeyPoint>> keys;
  orb->detect(images, keys, masks);
  orb->compute(images, keys, rows);
  CV_Assert(keys.size() == 2 && rows.size() == 2);
  for (size_t i = 0; i < rows.size(); ++i)
    featureRows(f, "batch" + std::to_string(i), keys[i], rows[i], orb->defaultNorm());

  MediaDirectory files;
  const auto path = files.file("detector.yml");
  orb->write(path);
  const auto restored = cv::ORB::create();
  restored->read(path);
  orbSettings(f, "orbRestored", restored);
  cv::FileStorage fs("features.yml", cv::FileStorage::WRITE | cv::FileStorage::MEMORY);
  orb->write(fs, "detector");
  text(f, "features/orbArchive", fs.releaseAndGetString());

  const auto sift = cv::SIFT::create(23, 4, 0.045, 8.5, 1.35, true);
  siftSettings(f, "siftFactory", sift);
  sift->setNFeatures(16);
  sift->setNOctaveLayers(3);
  sift->setContrastThreshold(0.025);
  sift->setEdgeThreshold(9.25);
  sift->setSigma(1.5);
  siftSettings(f, "siftSettings", sift);
  detect(f, "sift", sift, f.corners, mask);
  const auto bytes = cv::SIFT::create(14, 3, 0.04, 10, 1.6, CV_8U);
  siftSettings(f, "siftBytes", bytes);
  detect(f, "byteDescriptors", bytes, f.corners, cv::Mat());

  auto affine = cv::AffineFeature::create(orb, 1, 0, 1.5f, 90);
  std::vector<float> tilts, rolls;
  affine->getViewParams(tilts, rolls);
  std::vector<double> views(tilts.begin(), tilts.end());
  views.insert(views.end(), rolls.begin(), rolls.end());
  affine->setViewParams({1, 1}, {0, 90});
  affine->getViewParams(tilts, rolls);
  views.insert(views.end(), tilts.begin(), tilts.end());
  views.insert(views.end(), rolls.begin(), rolls.end());
  numbers(f, "features/views", views);
  detect(f, "affine", affine, f.corners, mask);
}

void regionSettings(Fixtures &f, const std::string &name, const cv::Ptr<cv::MSER> &p) {
  numbers(f, "features/" + name, {double(p->getDelta()), double(p->getMinArea()), double(p->getMaxArea()),
          p->getMaxVariation(), p->getMinDiversity(), double(p->getMaxEvolution()), p->getAreaThreshold(),
          p->getMinMargin(), double(p->getEdgeBlurSize()), double(p->getPass2Only())});
}

std::vector<double> outlines(const std::vector<std::vector<cv::Point>> &contours) {
  std::vector<double> data;
  for (const auto &row : contours) {
    data.push_back(double(row.size()));
    for (auto point : row) data.insert(data.end(), {double(point.x), double(point.y)});
  }
  return data;
}

void regions(Fixtures &f, const cv::Mat &mask) {
  auto mser = cv::MSER::create(7, 45, 870, 0.22, 0.14, 120, 1.03, 0.012, 3);
  regionSettings(f, "regionFactory", mser);
  mser->setDelta(6);
  mser->setMinArea(80);
  mser->setMaxArea(420);
  mser->setMaxVariation(0.35);
  mser->setMinDiversity(0.23);
  mser->setMaxEvolution(158);
  mser->setAreaThreshold(1.08);
  mser->setMinMargin(0.018);
  mser->setEdgeBlurSize(5);
  mser->setPass2Only(true);
  regionSettings(f, "regionSettings", mser);
  std::vector<std::vector<cv::Point>> regions;
  std::vector<cv::Rect> boxes;
  mser->detectRegions(f.corners, regions, boxes);
  CV_Assert(!boxes.empty() && boxes.size() == regions.size());
  std::vector<double> bounds;
  for (auto b : boxes) bounds.insert(bounds.end(), {double(b.x), double(b.y), double(b.width), double(b.height)});
  numbers(f, "features/boxes", bounds);
  numbers(f, "features/regions", outlines(regions));
  detect(f, "mser", mser, f.corners, mask);
}

void gfttSettings(Fixtures &f, const std::string &name, const cv::Ptr<cv::GFTTDetector> &p) {
  numbers(f, "features/" + name, {double(p->getMaxFeatures()), p->getQualityLevel(), p->getMinDistance(),
          double(p->getBlockSize()), double(p->getGradientSize()), double(p->getHarrisDetector()), p->getK()});
}

void corners(Fixtures &f, const cv::Mat &mask) {
  auto fast = cv::FastFeatureDetector::create(33, false, cv::FastFeatureDetector::TYPE_7_12);
  std::vector<double> params{double(fast->getThreshold()), double(fast->getNonmaxSuppression()), double(fast->getType())};
  fast->setThreshold(28);
  fast->setNonmaxSuppression(true);
  fast->setType(cv::FastFeatureDetector::TYPE_9_16);
  params.insert(params.end(), {double(fast->getThreshold()), double(fast->getNonmaxSuppression()), double(fast->getType())});
  numbers(f, "features/fastSettings", params);
  detect(f, "fast", fast, f.corners, mask);

  auto gftt = cv::GFTTDetector::create(18, 0.12, 4.5, 3, true, 0.065);
  gfttSettings(f, "gfttFactory", gftt);
  gftt->setMaxFeatures(12);
  gftt->setQualityLevel(0.08);
  gftt->setMinDistance(9.5);
  gftt->setBlockSize(5);
  gftt->setGradientSize(3);
  gftt->setHarrisDetector(false);
  gftt->setK(0.035);
  gfttSettings(f, "gfttSettings", gftt);
  detect(f, "gftt", gftt, f.corners, mask);
  auto gradient = cv::GFTTDetector::create(19, 0.15, 7.5, 3, 5, true, 0.05);
  gfttSettings(f, "gradientSettings", gradient);
  detect(f, "gradient", gradient, f.corners, cv::Mat());
}

void blobSettings(Fixtures &f, const std::string &name, const cv::SimpleBlobDetector::Params &p) {
  numbers(f, "features/" + name, {p.thresholdStep, p.minThreshold, p.maxThreshold, double(p.minRepeatability),
          p.minDistBetweenBlobs, double(p.filterByColor), double(p.blobColor), double(p.filterByArea),
          p.minArea, p.maxArea, double(p.filterByCircularity), p.minCircularity, p.maxCircularity,
          double(p.filterByInertia), p.minInertiaRatio, p.maxInertiaRatio, double(p.filterByConvexity),
          p.minConvexity, p.maxConvexity, double(p.collectContours)});
}

void blobs(Fixtures &f) {
  cv::Mat image(86, 120, CV_8U, cv::Scalar(253));
  cv::circle(image, {30, 25}, 9, cv::Scalar(10), -1);
  cv::circle(image, {79, 57}, 13, cv::Scalar(18), -1);
  cv::circle(image, {55, 33}, 3, cv::Scalar(5), -1);
  f.write("features/disks", image);
  cv::SimpleBlobDetector::Params params;
  blobSettings(f, "blobDefaults", params);
  params.minArea = 75;
  params.maxArea = 670;
  params.filterByCircularity = true;
  params.minCircularity = 0.7f;
  auto detector = cv::SimpleBlobDetector::create(params);
  blobSettings(f, "blobFactory", detector->getParams());
  params.thresholdStep = 12;
  params.minThreshold = 30;
  params.maxThreshold = 180;
  params.minRepeatability = 4;
  params.minDistBetweenBlobs = 14;
  params.collectContours = true;
  detector->setParams(params);
  blobSettings(f, "blobSettings", detector->getParams());
  detect(f, "blobs", detector, image, cv::Mat());
  numbers(f, "features/contours", outlines(detector->getBlobContours()));
}

}  // namespace

void detectors(Fixtures &f) {
  cv::Mat mask = cv::Mat::zeros(f.corners.size(), CV_8U);
  mask(cv::Rect(35, 29, 100, 91)).setTo(255);
  descriptors(f, mask);
  corners(f, mask);
  regions(f, mask);
  blobs(f);
  numbers(f, "features/enums", {cv::ORB::FAST_SCORE, cv::FastFeatureDetector::TYPE_9_16,
                                cv::FastFeatureDetector::FAST_N, cv::DescriptorMatcher::BRUTEFORCE_SL2,
                                cv::ANNIndex::DIST_ANGULAR});
}

}  // namespace generated
