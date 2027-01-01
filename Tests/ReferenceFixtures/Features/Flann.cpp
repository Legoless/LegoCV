#include "Checks.hpp"
#include "../Generated/Media.hpp"

#include <opencv2/features.hpp>
#include <opencv2/flann.hpp>

namespace generated {
namespace {

using namespace cv::flann;

void parameters(Fixtures &f, const std::string &name, const IndexParams &params) {
  std::vector<std::string> keys, strings;
  std::vector<FlannIndexType> types;
  std::vector<double> values;
  params.getAll(keys, types, strings, values);
  std::string entries;
  for (size_t i = 0; i < keys.size(); ++i) {
    // Except for strings OpenCV writes compiler-specific type names into strValues.
    entries += keys[i] + "=" + (types[i] == FLANN_INDEX_TYPE_STRING ? strings[i] : "") + "\n";
    values.push_back(static_cast<int>(types[i]));
  }
  text(f, "flann/" + name + "Keys", entries);
  numbers(f, "flann/" + name, values);
}

void settings(Fixtures &f) {
  IndexParams custom;
  custom.setAlgorithm(cvflann::FLANN_INDEX_LINEAR);
  custom.setString("title", "étoile");
  custom.setDouble("weight", 2.625);
  custom.setFloat("rate", -0.75f);
  custom.setBool("enabled", true);
  custom.setInt("count", 7);
  parameters(f, "custom", custom);
  text(f, "flann/title", custom.getString("title") + "/" + custom.getString("missing", "none"));
  numbers(f, "flann/values", {double(custom.getInt("count")), double(custom.getInt("missing", 9)),
                              custom.getDouble("weight"), custom.getDouble("missing", -2.25)});
  parameters(f, "linear", LinearIndexParams());
  parameters(f, "defaultTrees", KDTreeIndexParams());
  parameters(f, "trees", KDTreeIndexParams(7));
  parameters(f, "composite", CompositeIndexParams(2, 5, 6, cvflann::FLANN_CENTERS_GONZALES, 0.125f));
  parameters(f, "auto", AutotunedIndexParams(0.75f, 0.0625f, 0.125f, 0.375f));
  parameters(f, "clusters", HierarchicalClusteringIndexParams(7, cvflann::FLANN_CENTERS_KMEANSPP, 5, 21));
  parameters(f, "means", KMeansIndexParams(6, 9));
  parameters(f, "lsh", LshIndexParams(5, 7, 2));
  parameters(f, "saved", SavedIndexParams("saved.idx"));
  parameters(f, "search", SearchParams());
  parameters(f, "explore", SearchParams(19, 0.0625f, false, true));
  numbers(f, "flann/enums", {cvflann::FLANN_INDEX_KDTREE, cvflann::FLANN_CENTERS_KMEANSPP,
                             cvflann::FLANN_DIST_HAMMING, FLANN_INDEX_TYPE_STRING, cvflann::FLANN_DIST_CS,
                             cvflann::FLANN_DIST_KL, cvflann::MAX_DIST});
}

void state(std::vector<double> &values, const Index &index) {
  values.push_back(index.getAlgorithm());
  values.push_back(index.getDistance());
}

void searchTolerance(Fixtures &f) {
  // A single, deterministic tree with one point per leaf. Increasing eps
  // prunes the branch with the exact nearest point and one in-radius leaf.
  const cv::Mat train = cv::Mat_<float>({8, 2}, {0, 1, 1, 3, 5, 0, 7, 5, 2, 8, 4, 9, 8, 2, 9, 7});
  const cv::Mat query = cv::Mat_<float>({1, 2}, {0, 5.5f});
  f.write("Generated/flann/searchData", train);
  IndexParams params;
  params.setAlgorithm(cvflann::FLANN_INDEX_KDTREE_SINGLE);
  params.setInt("leaf_max_size", 1);
  Index index(train, params);
  const SearchParams approximate(32, 2.f);
  cv::Mat ids, distances, fastIds, fastDistances;
  index.knnSearch(query, ids, distances, 1);
  index.knnSearch(query, fastIds, fastDistances, 1, approximate);
  CV_Assert(ids.at<int>(0) != fastIds.at<int>(0));
  numbers(f, "flann/epsilonNearest", {double(ids.at<int>(0)), distances.at<float>(0),
                                     double(fastIds.at<int>(0)), fastDistances.at<float>(0)});
  const int count = index.radiusSearch(query, ids, distances, 22, 8);
  const int fastCount = index.radiusSearch(query, fastIds, fastDistances, 22, 8, approximate);
  CV_Assert(count > fastCount && fastCount > 0);
  numbers(f, "flann/epsilonCounts", {double(count), double(fastCount)});
  f.write("Generated/flann/fullRadiusIds", ids);
  f.write("Generated/flann/fullRadiusDists", distances);
  f.write("Generated/flann/fastRadiusIds", fastIds);
  f.write("Generated/flann/fastRadiusDists", fastDistances);
}

}  // namespace

void flann(Fixtures &f) {
  settings(f);
  searchTolerance(f);
  const cv::Mat train = cv::Mat_<float>({6, 3}, {2, 9, 0, 4, 2, 1, 3, 6, 7, 8, -2, 3, 0, 0, 1, 5, 4, 3});
  const cv::Mat query = cv::Mat_<float>({2, 3}, {3, 2, 1, 6, 4, 4});
  cv::Mat indices, distances;
  std::vector<double> states;
  Index index(train, LinearIndexParams());
  state(states, index);
  index.knnSearch(query, indices, distances, 3);
  f.write("Generated/flann/nearest", indices);
  f.write("Generated/flann/squared", distances);
  index.build(train, KDTreeIndexParams(1), cvflann::FLANN_DIST_L1);
  state(states, index);
  index.knnSearch(query, indices, distances, 2, SearchParams(-1, 0, true, true));
  f.write("Generated/flann/kdNearest", indices);
  f.write("Generated/flann/manhattan", distances);
  const int count = index.radiusSearch(query.row(0), indices, distances, 6.5, 5, SearchParams(-1));
  states.push_back(count);
  f.write("Generated/flann/inRadius", indices);
  f.write("Generated/flann/radii", distances);

  MediaDirectory files;
  const auto path = files.file("tree.idx");
  index.save(path);
  index.release();
  Index loaded;
  states.push_back(loaded.load(train, path));
  state(states, loaded);
  loaded.knnSearch(query, indices, distances, 2);
  f.write("Generated/flann/loaded", indices);
  f.write("Generated/flann/loadedDists", distances);
  Index saved(train, SavedIndexParams(path));
  state(states, saved);
  numbers(f, "flann/states", states);

  // LSH sets the metric to Hamming. An exact training row must find itself.
  cv::Mat bits(3, 16, CV_8U);
  for (int i = 0; i < 48; ++i) bits.data[i] = uchar(5 * i + 3);
  Index lsh(bits, LshIndexParams(4, 5, 1));
  lsh.knnSearch(bits.row(1), indices, distances, 1);
  numbers(f, "flann/binary", {double(lsh.getAlgorithm()), double(lsh.getDistance()),
                              double(indices.at<int>(0)), double(distances.at<int>(0))});

  cv::FlannBasedMatcher matcher(cv::makePtr<LinearIndexParams>(), cv::makePtr<SearchParams>(-1));
  std::vector<cv::DMatch> matches;
  matcher.match(query, train, matches);
  std::vector<double> result;
  for (const auto &m : matches)
    result.insert(result.end(), {double(m.queryIdx), double(m.trainIdx), double(m.imgIdx), m.distance});
  numbers(f, "flann/matches", result);
}

}  // namespace generated
