#include "Bindings.hpp"

#include <opencv2/core/bindings_utils.hpp>
#include <opencv2/core/ocl.hpp>
#include <opencv2/features.hpp>
#include <opencv2/video/tracking.hpp>

namespace generated {

void conversions(Fixtures &f) {
  cv::Mat input = cv::Mat_<uchar>({2, 2}, {1, 2, 3, 4});
  cv::Mat copied;
  cv::utils::FunctionParams params;
  params.lambda = 9;
  params.sigma = 2.5;
  std::vector<cv::Rect> rects;
  cv::utils::generateVectorOfRect(2, rects);
  const std::vector<cv::String> parts{
      cv::utils::dumpBool(true), cv::utils::dumpInt(-8), cv::utils::dumpInt64(5000000000),
      cv::utils::dumpSizeT(5000000000), cv::utils::dumpFloat(0.125f), cv::utils::dumpDouble(1.25),
      cv::utils::dumpCString("café"), cv::utils::dumpString("naïve"),
      cv::utils::dumpVectorOfInt({3, -7, 0}), cv::utils::dumpVectorOfDouble({1.25, 2.5}),
      cv::utils::dumpVectorOfRect(rects), cv::utils::dumpVec2i(cv::Vec2i(12, 14)),
      cv::utils::dumpRange(cv::Range::all()), cv::utils::dumpInputArray(input),
      cv::utils::dumpInputArrayOfArrays(std::vector<cv::Mat>{input, input}),
      cv::utils::copyMatAndDumpNamedArguments(input, copied, params),
      cv::utils::testOverloadResolution(2), cv::utils::testOverloadResolution(cv::Rect(1, 2, 3, 4)),
      cv::utils::nested::OriginalClassName::originalName()};
  std::string result;
  for (const auto &part : parts) result += part + "\n";
  text(f, "bridges", result);
  f.write("Generated/copy", copied);
  using Nested = cv::utils::nested::OriginalClassName;
  auto defaults = Nested::create();
  auto explicitParams = Nested::create(Nested::Params(29, 1.25f));
  auto boxes = cv::utils::testRotatedRectVector(1, 2, 3, 4, 5);
  std::vector<double> values{double(defaults->getIntParam()), defaults->getFloatParam(),
                             double(explicitParams->getIntParam()), explicitParams->getFloatParam()};
  for (const auto &box : boxes) {
    values.insert(values.end(), {box.center.x, box.center.y, box.size.width, box.size.height, box.angle});
  }
  numbers(f, "nested", values);
  cv::Mat fetched;
  cv::utils::testAsyncArray(input).get(fetched);
  f.write("Generated/async", fetched);

  // KalmanFilter::predict returns a reference to the same working matrix on each call.
  cv::KalmanFilter filter(2, 1);
  filter.transitionMatrix = cv::Mat_<float>({2, 2}, {1, 1, 0, 1});
  filter.statePost = cv::Mat_<float>({2, 1}, {2, 3});
  f.write("Generated/initialState", filter.statePost);
  cv::Mat first = filter.predict().clone();
  cv::Mat second = filter.predict().clone();
  f.write("Generated/firstPrediction", first);
  f.write("Generated/secondPrediction", second);

  cv::Mat train = cv::Mat_<float>({2, 2}, {0, 0, 3, 4});
  cv::Mat query = cv::Mat_<float>({1, 2}, {3, 4});
  auto matcher = cv::BFMatcher::create(cv::NORM_L2);
  matcher->add(std::vector<cv::Mat>{train});
  std::vector<cv::DMatch> matches;
  matcher->match(query, matches);
  f.write("Generated/trainingData", matcher->getTrainDescriptors().at(0));
  const auto &match = matches.at(0);
  numbers(f, "match", {double(match.queryIdx), double(match.trainIdx), double(match.imgIdx), match.distance});

  // The disabled OpenCL backend throws for hardware properties, except for localMemType.
  // Empty devices have no hardware properties in the enabled backend either.
  cv::ocl::Device device;
  numbers(f, "device", {double(device.localMemType()), double(cv::Error::OpenCLApiCallError),
                        double(cv::ocl::Device::NO_CACHE), double(cv::ocl::Device::UNKNOWN_VENDOR)});

  std::vector<cv::Mat> images;
  std::vector<int> integers;
  cv::utils::generateVectorOfMat(2, 3, 5, CV_16S, images);
  cv::utils::generateVectorOfInt(7, integers);
  const auto box = cv::utils::testRotatedRect(1.5f, -2, 9, 4.5f, 27);
  const std::string descriptions =
      cv::utils::dumpInputOutputArray(input) + "\n" + cv::utils::dumpInputOutputArrayOfArrays(images) + "\n" +
      cv::utils::dumpRect({-4, 3, 11, 5}) + "\n" + cv::utils::dumpRotatedRect(box) + "\n" +
      cv::utils::dumpTermCriteria({cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 19, 0.125}) + "\n" +
      cv::utils::testReservedKeywordConversion(12, -3, 7);
  text(f, "values/inout", descriptions);
  f.write("core/firstVectorImage", images[0]);
  f.write("core/secondVectorImage", images[1]);
  integers.push_back(cv::utils::testOverwriteNativeMethod(-13));
  integers.push_back(cv::utils::nested::testEchoBooleanFunction(true));
  numbers(f, "values/integerList", {integers.begin(), integers.end()});
}

}  // namespace generated
