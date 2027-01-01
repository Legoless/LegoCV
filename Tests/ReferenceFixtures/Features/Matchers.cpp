#include "Checks.hpp"
#include "../Generated/Media.hpp"
#include "../Generated/MediaNetworks.hpp"

#include <opencv2/features.hpp>
#include <opencv2/flann.hpp>

namespace generated {
namespace {

using Matches = std::vector<cv::DMatch>;
using Groups = std::vector<Matches>;

void save(Fixtures &f, const std::string &name, const Groups &groups) {
  std::vector<double> values{double(groups.size())};
  for (const auto &row : groups) {
    values.push_back(double(row.size()));
    for (const auto &m : row)
      values.insert(values.end(), {double(m.queryIdx), double(m.trainIdx), double(m.imgIdx), m.distance});
  }
  numbers(f, "matches/" + name, values);
}

struct Data {
  cv::Mat query = cv::Mat_<float>({3, 3}, {2, 1, 0, 5, 6, 3, 1, 3, 8});
  cv::Mat train = cv::Mat_<float>({5, 3}, {3, 2, 1, 8, 6, 2, 1, 5, 9, 0, 0, 1, 4, 4, 3});
  cv::Mat mask = cv::Mat_<uchar>({3, 5}, {0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0});
};

void comparisons(Fixtures &f, const std::string &name, const cv::Ptr<cv::DescriptorMatcher> &matcher) {
  const Data d;
  Matches flat;
  Groups grouped;
  matcher->match(d.query, d.train, flat, d.mask);
  save(f, name + "Direct", {flat});
  matcher->knnMatch(d.query, d.train, grouped, 2, d.mask, false);
  save(f, name + "Knn", grouped);
  grouped.clear();
  matcher->knnMatch(d.query, d.train, grouped, 2, d.mask, true);
  save(f, name + "Compact", grouped);
  grouped.clear();
  matcher->radiusMatch(d.query, d.train, grouped, 4.75f, d.mask, true);
  save(f, name + "Radius", grouped);
  const std::vector<cv::Mat> collection{d.train.rowRange(0, 2), d.train.rowRange(2, 5)};
  const std::vector<cv::Mat> masks{d.mask.colRange(0, 2).clone(), d.mask.colRange(2, 5).clone()};
  matcher->add(collection);
  matcher->train();
  const auto &stored = matcher->getTrainDescriptors();
  CV_Assert(stored.size() == 2);
  f.write("matches/" + name + "First", stored[0]);
  f.write("matches/" + name + "Second", stored[1]);
  flat.clear();
  matcher->match(d.query, flat, masks);
  save(f, name + "Stored", {flat});
  grouped.clear();
  matcher->knnMatch(d.query, grouped, 2, masks, true);
  save(f, name + "StoredKnn", grouped);
  grouped.clear();
  matcher->radiusMatch(d.query, grouped, 4.75f, masks, false);
  save(f, name + "StoredRadius", grouped);
  numbers(f, "matches/" + name + "State", {double(matcher->isMaskSupported()), double(matcher->empty()),
          double(matcher->clone(true)->empty())});
}

void conventional(Fixtures &f, MediaDirectory &files) {
  const Data d;
  // Two queries prefer the first train row, but only one is its nearest neighbor.
  const cv::Mat queries = cv::Mat_<float>({3, 2}, {0, 0, 1, 1, 8, 4});
  const cv::Mat train = cv::Mat_<float>({3, 2}, {0, 0, 8, 3, 12, 7});
  Matches all, mutual;
  cv::BFMatcher(cv::NORM_L1).match(queries, train, all);
  cv::BFMatcher(cv::NORM_L1, true).match(queries, train, mutual);
  CV_Assert(all.size() == 3 && mutual.size() == 2);
  save(f, "crossCheck", {all, mutual});
  const auto brute = cv::BFMatcher::create(cv::NORM_L2);
  comparisons(f, "bf", brute);
  const auto clone = brute->clone(false);
  brute->clear();
  Matches flat;
  clone->match(d.query, flat);
  save(f, "clone", {flat});
  const cv::Ptr<cv::DescriptorMatcher> flann = cv::makePtr<cv::FlannBasedMatcher>(cv::makePtr<cv::flann::LinearIndexParams>(),
                                                       cv::makePtr<cv::flann::SearchParams>(13, 0.125f, true));
  comparisons(f, "flann", flann);
  const auto path = files.file("matcher.yml");
  flann->write(path);
  const cv::Ptr<cv::DescriptorMatcher> restored = cv::FlannBasedMatcher::create();
  restored->read(path);
  restored->match(d.query, d.train, flat);
  save(f, "restored", {flat});
  cv::FileStorage fs("features.yml", cv::FileStorage::WRITE | cv::FileStorage::MEMORY);
  restored->write(fs, "matcher");
  text(f, "matches/archive", fs.releaseAndGetString());

  const cv::Mat bytes = cv::Mat_<uchar>({4, 3}, {1, 5, 12, 4, 7, 63, 26, 13, 2, 5, 2, 104});
  const cv::Mat ask = cv::Mat_<uchar>({2, 3}, {0, 1, 10, 4, 3, 60});
  f.write("matches/bits", bytes);
  f.write("matches/ask", ask);
  Groups factories;
  for (auto type : {cv::DescriptorMatcher::BRUTEFORCE, cv::DescriptorMatcher::BRUTEFORCE_L1,
                    cv::DescriptorMatcher::BRUTEFORCE_SL2, cv::DescriptorMatcher::FLANNBASED}) {
    cv::DescriptorMatcher::create(type)->match(d.query, d.train, flat);
    factories.push_back(flat);
  }
  for (auto type : {cv::DescriptorMatcher::BRUTEFORCE_HAMMING, cv::DescriptorMatcher::BRUTEFORCE_HAMMINGLUT}) {
    cv::DescriptorMatcher::create(type)->match(ask, bytes, flat);
    factories.push_back(flat);
  }
  cv::DescriptorMatcher::create("BruteForce-Hamming(2)")->match(ask, bytes, flat);
  factories.push_back(flat);
  save(f, "factories", factories);
}

// DISK has four outputs. The query descriptors choose the train indices,
// and each score depends on the normalized position in the corresponding image.
std::vector<uchar> diskPairs() {
  using namespace network;
  Bytes graph = message(2, "pairs");
  const auto reduce = list("axes", {2}) + attribute("keepdims", 0);
  for (const std::string side : {"0", "1"}) {
    const auto keys = "kpts" + side, data = "desc" + side, ids = "ids" + side;
    const auto matches = "matches" + side, scores = "mscores" + side;
    graph += message(11, tensor(keys, {1, 3, 2})) + message(11, tensor(data, {1, 3, 2}));
    graph += node("ReduceMax", {data}, ids, reduce);
    graph += node("Cast", {ids}, matches, attribute("to", 7));
    graph += node("ReduceMax", {keys}, scores, reduce);
    graph += message(12, tensor(matches, {1, 3}, 7)) + message(12, tensor(scores, {1, 3}));
  }
  return model(graph);
}

void neural(Fixtures &f, MediaDirectory &files) {
  const auto graph = network::matching();
  const auto path = files.file("matching.onnx");
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char *>(graph.data()), graph.size());
  const cv::Mat query = cv::Mat_<float>({3, 2}, {0, 2, 1, 1, 2, 0});
  const cv::Mat train = cv::Mat_<float>({3, 2}, {0.875f, 0, 0.25f, 0, 0.625f, 0});
  const cv::Mat qk = cv::Mat_<float>({3, 2}, {9, 21, 17, 8, 31, 25});
  const cv::Mat tk = cv::Mat_<float>({3, 2}, {11, 3, 15, 25, 27, 8});
  const auto matcher = cv::LightGlueMatcher::create(graph, 0.6f);
  std::vector<double> values{double(matcher->getKeypointNormalization()), double(matcher->isMaskSupported())};
  matcher->setKeypointNormalization(cv::LG_NORM_MAX_SIDE);
  values.push_back(matcher->getKeypointNormalization());
  values.push_back(cv::LG_ALIKED);
  values.push_back(cv::LG_DISK);
  numbers(f, "matches/normalization", values);
  matcher->setPairInfo(qk, tk, {42, 33}, {36, 27});
  Matches flat;
  matcher->match(query, train, flat);
  save(f, "neural", {flat});
  matcher->clearPairInfo();
  const auto fileModel = cv::LightGlueMatcher::create(path, 0.8f);
  const std::vector<cv::KeyPoint> a{{9, 21, 2}, {17, 8, 4}, {31, 25, 3}};
  const std::vector<cv::KeyPoint> b{{11, 3, 5}, {15, 25, 3}, {27, 8, 3}};
  fileModel->setImagePairInfo(a, b, {42, 33}, {36, 27});
  fileModel->add(std::vector<cv::Mat>{train});
  Groups groups;
  fileModel->knnMatch(query, groups, 1);
  save(f, "neuralStored", groups);

  const auto bidirectional = diskPairs();
  f.write("matches/diskPairs", cv::Mat(bidirectional, true));
  const auto disk = cv::LightGlueMatcher::create(bidirectional, 0.25f, 0, 0, cv::LG_DISK);
  const cv::Mat labels = cv::Mat_<float>({3, 2}, {0, 2, 0, 1, 0, 0});
  disk->setImagePairInfo(a, b, {42, 33}, {36, 27});
  disk->match(labels, train, flat);
  save(f, "disk", {flat});
  disk->setKeypointNormalization(cv::LG_NORM_MAX_SIDE);
  disk->setPairInfo(qk, tk, {42, 33}, {36, 27});
  disk->match(labels, train, flat);
  save(f, "maxSide", {flat});
}

void approximate(Fixtures &f, MediaDirectory &files) {
  const Data d;
  const cv::Mat points = cv::Mat_<float>({8, 2}, {0, 1, 1, 3, 5, 0, 7, 5, 2, 8, 4, 9, 8, 2, 9, 7});
  const cv::Mat query = cv::Mat_<float>({1, 2}, {1, 2});
  auto tree = cv::ANNIndex::create(2);
  tree->setSeed(94);
  tree->addItems(points);
  tree->build(1);
  // Looking in only the first leaf returns fewer than six neighbors.
  // Give unwritten rows distinct sentinels in the two destinations.
  cv::Mat limited(1, 6, CV_32S, cv::Scalar(-9)), costs(1, 6, CV_32F, cv::Scalar(-11));
  tree->knnSearch(query, limited, costs, 6, 1);
  CV_Assert(limited.at<int>(5) == -9 && costs.at<float>(5) == -11);
  f.write("matches/limitedIds", limited);
  f.write("matches/limitedDists", costs);
  tree->knnSearch(query, limited, costs, 6);
  CV_Assert(limited.at<int>(5) >= 0);
  f.write("matches/defaultIds", limited);
  f.write("matches/defaultDists", costs);
  cv::Mat ids, distances;
  std::vector<double> sizes;
  for (auto metric : {cv::ANNIndex::DIST_EUCLIDEAN, cv::ANNIndex::DIST_MANHATTAN,
                      cv::ANNIndex::DIST_ANGULAR, cv::ANNIndex::DIST_DOTPRODUCT, cv::ANNIndex::DIST_HAMMING}) {
    const auto name = "matches/ann" + std::to_string(int(metric));
    const auto index = cv::ANNIndex::create(3, metric);
    index->setSeed(791);
    cv::Mat train, query;
    d.train.convertTo(train, metric == cv::ANNIndex::DIST_HAMMING ? CV_8U : CV_32F);
    d.query.convertTo(query, train.type());
    index->addItems(train);
    index->build(3);
    sizes.insert(sizes.end(), {double(index->getItemNumber()), double(index->getTreeNumber())});
    index->knnSearch(query, ids, distances, 3, 60);
    f.write(name + "Ids", ids);
    f.write(name + "Distances", distances);
  }
  const auto path = files.file("search.ann");
  const auto index = cv::ANNIndex::create(3);
  index->setSeed(71);
  index->addItems(d.train);
  index->build(2);
  index->save(path, true);
  const auto loaded = cv::ANNIndex::create(3);
  loaded->load(path, true);
  loaded->knnSearch(d.query, ids, distances, 2);
  f.write("matches/annLoaded", ids);
  f.write("matches/annLoadedDistances", distances);
  const auto disk = cv::ANNIndex::create(3);
  sizes.push_back(disk->setOnDiskBuild(files.file("disk.ann")));
  disk->addItems(d.train);
  disk->build(2);
  disk->knnSearch(d.query, ids, distances, 2);
  f.write("matches/annDisk", ids);
  f.write("matches/annDiskDistances", distances);
  numbers(f, "matches/sizes", sizes);
}

}  // namespace

void matchers(Fixtures &f) {
  MediaDirectory files;
  conventional(f, files);
  neural(f, files);
  approximate(f, files);
}

}  // namespace generated
