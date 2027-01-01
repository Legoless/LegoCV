#include "Media.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace generated {
namespace {

using namespace cv;

void sparse(Fixtures &f, const Mat &a, const Mat &b) {
  std::vector<Mat> pyramid;
  const int level = buildOpticalFlowPyramid(a, pyramid, {9, 7}, 2, true, BORDER_REPLICATE, BORDER_CONSTANT, false);
  numbers(f, "video/pyramid", {double(level), double(pyramid.size())});
  for (size_t i = 0; i < pyramid.size(); ++i)
    f.write("video/level" + std::to_string(i), pyramid[i]);

  auto lk = SparsePyrLKOpticalFlow::create();
  auto settings = [&] {
    const auto window = lk->getWinSize();
    const auto stop = lk->getTermCriteria();
    return std::vector<double>{double(window.width), double(window.height), double(lk->getMaxLevel()), double(stop.type),
                               double(stop.maxCount), stop.epsilon, double(lk->getFlags()), lk->getMinEigThreshold()};
  };
  numbers(f, "video/sparseDefaults", settings());
  TermCriteria stop(TermCriteria::COUNT | TermCriteria::EPS, 17, 0.005);
  lk->setWinSize({11, 9});
  lk->setMaxLevel(1);
  lk->setTermCriteria(stop);
  lk->setFlags(OPTFLOW_USE_INITIAL_FLOW | OPTFLOW_LK_GET_MIN_EIGENVALS);
  lk->setMinEigThreshold(1e-5);
  numbers(f, "video/sparseSettings", settings());

  Mat points = Mat_<Point2f>({5, 1}, {{10, 9}, {15, 21}, {23, 19}, {28, 8}, {33, 16}});
  f.write("video/points", points);
  Mat next, status, error;
  calcOpticalFlowPyrLK(a, b, points, next, status, error);
  CV_Assert(countNonZero(status) == 5);
  f.write("video/locations", next);
  f.write("video/status", status);
  f.write("video/error", error);
  next = points + Scalar(0.75, -0.5);
  f.write("video/initialPoints", next);
  lk->calc(a, b, points, next, status, error);
  CV_Assert(countNonZero(status) == 5);
  f.write("video/refinedPoints", next);
  f.write("video/refinedStatus", status);
  f.write("video/eigenvalues", error);

  // No gradient means no track. OpenCV leaves the corresponding error
  // entries untouched, so the binding starts them at zero.
  const Mat flat(a.size(), CV_8U, Scalar(91));
  error.setTo(0);
  calcOpticalFlowPyrLK(flat, flat, points, next, status, error);
  CV_Assert(countNonZero(status) == 0 && countNonZero(error) == 0);
  f.write("video/lostLocations", next);
  f.write("video/lostStatus", status);
  f.write("video/lostError", error);
  Mat other, flags, residuals = Mat::zeros(error.size(), error.type());
  SparsePyrLKOpticalFlow::create()->calc(flat, flat, points, other, flags, residuals);
  CV_Assert(norm(other, next, NORM_INF) == 0 && countNonZero(flags) == 0 && countNonZero(residuals) == 0);
}

void dense(Fixtures &f, const Mat &a, const Mat &b) {
  const Mat initial(a.size(), CV_32FC2, Scalar(0.5, -0.75));
  f.write("video/initialFlow", initial);
  Mat flow = initial.clone();
  calcOpticalFlowFarneback(a, b, flow, 0.65, 2, 9, 3, 5, 1.1, OPTFLOW_USE_INITIAL_FLOW);
  f.write("video/farneback", flow);
  auto fb = FarnebackOpticalFlow::create();
  auto settings = [&] {
    return std::vector<double>{double(fb->getNumLevels()), fb->getPyrScale(), double(fb->getFastPyramids()),
                               double(fb->getWinSize()), double(fb->getNumIters()), double(fb->getPolyN()),
                               fb->getPolySigma(), double(fb->getFlags())};
  };
  numbers(f, "video/farnebackDefaults", settings());
  fb->setNumLevels(2);
  fb->setPyrScale(0.5);
  fb->setFastPyramids(true);
  fb->setWinSize(11);
  fb->setNumIters(4);
  fb->setPolyN(7);
  fb->setPolySigma(1.5);
  fb->setFlags(OPTFLOW_FARNEBACK_GAUSSIAN);
  numbers(f, "video/farnebackSettings", settings());
  fb->calc(a, b, flow);
  f.write("video/gaussianFlow", flow);
  fb->collectGarbage();

  auto refine = VariationalRefinement::create();
  auto refinement = [&] {
    return std::vector<double>{double(refine->getFixedPointIterations()), double(refine->getSorIterations()),
                               refine->getOmega(), refine->getAlpha(), refine->getDelta(),
                               refine->getGamma(), refine->getEpsilon()};
  };
  numbers(f, "video/variationDefaults", refinement());
  refine->setFixedPointIterations(2);
  refine->setSorIterations(3);
  refine->setOmega(1.25f);
  refine->setAlpha(15.f);
  refine->setDelta(3.f);
  refine->setGamma(7.f);
  refine->setEpsilon(0.04f);
  numbers(f, "video/variationSettings", refinement());
  flow = initial.clone();
  refine->calc(a, b, flow);
  f.write("video/variation", flow);
  std::vector<Mat> parts;
  split(initial, parts);
  refine->calcUV(a, b, parts[0], parts[1]);
  f.write("video/horizontal", parts[0]);
  f.write("video/vertical", parts[1]);
  refine->collectGarbage();
}

void inverseSearch(Fixtures &f, const Mat &a, const Mat &b) {
  auto dis = DISOpticalFlow::create(DISOpticalFlow::PRESET_MEDIUM);
  auto settings = [&] {
    return std::vector<double>{
        double(dis->getFinestScale()), double(dis->getCoarsestScale()), double(dis->getPatchSize()),
        double(dis->getPatchStride()), double(dis->getGradientDescentIterations()),
        double(dis->getVariationalRefinementIterations()), dis->getVariationalRefinementAlpha(),
        dis->getVariationalRefinementDelta(), dis->getVariationalRefinementGamma(),
        dis->getVariationalRefinementEpsilon(), double(dis->getUseMeanNormalization()),
        double(dis->getUseSpatialPropagation())};
  };
  numbers(f, "video/disDefaults", settings());
  dis->setFinestScale(0);
  dis->setCoarsestScale(0);
  dis->setPatchSize(6);
  dis->setPatchStride(2);
  dis->setGradientDescentIterations(8);
  dis->setVariationalRefinementIterations(2);
  dis->setVariationalRefinementAlpha(14.f);
  dis->setVariationalRefinementDelta(3.f);
  dis->setVariationalRefinementGamma(8.f);
  dis->setVariationalRefinementEpsilon(0.02f);
  dis->setUseMeanNormalization(false);
  dis->setUseSpatialPropagation(false);
  numbers(f, "video/disSettings", settings());
  Mat flow;
  dis->calc(a, b, flow);
  f.write("video/dis", flow);
  dis->collectGarbage();
}

void registration(Fixtures &f, const Mat &a, const Mat &b) {
  Mat first = Mat::zeros(a.size(), CV_8U), second = first.clone();
  first(Rect(1, 2, 44, 35)).setTo(255);
  second(Rect(4, 1, 42, 37)).setTo(255);
  f.write("video/firstMask", first);
  f.write("video/secondMask", second);
  std::vector<double> scores{computeECC(a, b, first)};
  Mat warp;
  scores.push_back(findTransformECC(a, b, warp));
  f.write("video/affine", warp);
  const TermCriteria stop(TermCriteria::COUNT | TermCriteria::EPS, 15, 1e-5);
  Mat seed = Mat_<float>({2, 3}, {1, 0, 0.5f, 0, 1, -0.25f});
  f.write("video/seed", seed);
  warp = seed.clone();
  scores.push_back(findTransformECC(a, b, warp, MOTION_TRANSLATION, stop, second, 3));
  f.write("video/translation", warp);
  warp = seed.clone();
  scores.push_back(findTransformECCWithMask(a, b, first, second, warp, MOTION_EUCLIDEAN, stop, 5));
  f.write("video/rigid", warp);
  ECCParameters params;
  numbers(f, "video/eccDefaults", {double(params.motionType), double(params.criteria.type),
          double(params.criteria.maxCount), params.criteria.epsilon, double(params.itersPerLevel.size()),
          double(params.gaussFiltSize), double(params.nlevels), double(params.interpolation)});
  params.motionType = MOTION_TRANSLATION;
  params.nlevels = 2;
  params.criteria = stop;
  params.itersPerLevel = {12, 8};
  params.gaussFiltSize = 3;
  warp = seed.clone();
  scores.push_back(findTransformECCMultiScale(a, b, warp, params, first, second));
  f.write("video/multiscale", warp);
  numbers(f, "video/correlation", scores);

  std::vector<double> without{computeECC(a, b, noArray())};
  warp = seed.clone();
  without.push_back(findTransformECC(a, b, warp, MOTION_TRANSLATION, stop, noArray(), 3));
  f.write("video/unmasked", warp);
  warp = seed.clone();
  without.push_back(findTransformECCWithMask(a, b, first, noArray(), warp, MOTION_EUCLIDEAN, stop, 5));
  f.write("video/templateOnly", warp);
  warp = seed.clone();
  without.push_back(findTransformECCWithMask(a, b, noArray(), second, warp, MOTION_EUCLIDEAN, stop, 5));
  f.write("video/inputOnly", warp);
  warp = seed.clone();
  without.push_back(findTransformECCMultiScale(a, b, warp, params, noArray(), noArray()));
  f.write("video/unmaskedPyramid", warp);
  numbers(f, "video/optionalMasks", without);
}

}  // namespace

void videoFlow(Fixtures &f) {
  Mat a(40, 48, CV_8U), b;
  for (int y = 0; y < a.rows; ++y)
    for (int x = 0; x < a.cols; ++x)
      a.at<uchar>(y, x) = static_cast<uchar>(12 + (13 * x + 7 * y + 17 * x * y) % 229);
  GaussianBlur(a, a, {3, 3}, 0.8);
  rectangle(a, Rect(9, 8, 13, 16), Scalar(35), FILLED);
  circle(a, {34, 20}, 6, Scalar(225), FILLED);
  warpAffine(a, b, Mat_<float>({2, 3}, {1, 0, 1, 0, 1, -1}), a.size(), INTER_NEAREST, BORDER_REFLECT_101);
  f.write("video/first", a);
  f.write("video/second", b);
  sparse(f, a, b);
  dense(f, a, b);
  inverseSearch(f, a, b);
  registration(f, a, b);
  numbers(f, "video/flowOptions", {MOTION_EUCLIDEAN, DISOpticalFlow::PRESET_MEDIUM});

  const MediaDirectory dir;
  const auto path = dir.file("field.flo");
  const Mat field = Mat_<Point2f>({2, 3}, {{-1, 2}, {0, 7}, {4, 2.5f}, {1, -3}, {8, 2}, {1.5f, 0.25f}});
  CV_Assert(writeOpticalFlow(path, field));
  f.write("video/fileFlow", readOpticalFlow(path));
  std::ifstream stream(path, std::ios::binary);
  const std::vector<uchar> bytes{std::istreambuf_iterator<char>(stream), {}};
  f.write("video/floBytes", Mat(bytes, true));
}

}  // namespace generated
