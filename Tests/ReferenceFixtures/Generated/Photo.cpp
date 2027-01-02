#include "Media.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>
#include <opencv2/photo/ccm.hpp>
#include <opencv2/photo/segmentation.hpp>

namespace generated {
namespace {

using namespace cv;

void denoise(Fixtures &f, const Mat &src, const Mat &gray) {
  Mat out;
  const std::vector<float> strengths{2.f, 8.f, 5.f};
  fastNlMeansDenoising(gray, out);
  f.write("photo/denoise", out);
  fastNlMeansDenoising(src, out, std::vector<float>{6.f});
  f.write("photo/channelsDefault", out);
  fastNlMeansDenoisingColored(src, out);
  f.write("photo/coloredDefault", out);
  fastNlMeansDenoising(src, out, strengths, 3, 5, NORM_L1);
  f.write("photo/channels", out);
  fastNlMeansDenoisingColored(src, out, 4.f, 9.f, 3, 7);
  f.write("photo/colored", out);

  std::vector<Mat> frames{src + Scalar(2, 8, 3), src, src - Scalar(3, 1, 5)};
  std::vector<Mat> observations{gray + 3, gray, gray - 5};
  for (size_t i : {0, 2}) {
    f.write("photo/color" + std::to_string(i), frames[i]);
    f.write("photo/mono" + std::to_string(i), observations[i]);
  }
  fastNlMeansDenoisingMulti(observations, out, 1, 3, 5.f, 3, 7);
  f.write("photo/multi", out);
  fastNlMeansDenoisingMulti(observations, out, 1, 3);
  f.write("photo/multiDefault", out);
  fastNlMeansDenoisingMulti(frames, out, 1, 3, std::vector<float>{6.f});
  f.write("photo/multiChannelsDefault", out);
  fastNlMeansDenoisingColoredMulti(frames, out, 1, 3);
  f.write("photo/multiColorDefault", out);
  fastNlMeansDenoisingMulti(frames, out, 1, 3, strengths, 3, 5, NORM_L1);
  f.write("photo/multiChannels", out);
  fastNlMeansDenoisingColoredMulti(frames, out, 1, 3, 6.f, 10.f, 3, 7);
  f.write("photo/multiColor", out);
  denoise_TVL1(observations, out, 0.75, 8);
  f.write("photo/tvl1", out);
}

void edits(Fixtures &f, const Mat &src) {
  Mat out, color;
  Mat mask = Mat::zeros(src.size(), CV_8U);
  rectangle(mask, Rect(2, 3, 18, 15), Scalar(255), FILLED);
  f.write("photo/mask", mask);
  const Mat background = f.scene(Rect(31, 25, 32, 24)).clone();
  f.write("photo/background", background);
  seamlessClone(src, background, mask.clone(), Point(17, 11), out, MIXED_CLONE);
  f.write("photo/clone", out);
  colorChange(src, mask.clone(), out, 1.4f, 0.8f, 1.2f);
  f.write("photo/change", out);
  illuminationChange(src, mask.clone(), out, 0.4f, 0.6f);
  f.write("photo/illumination", out);
  textureFlattening(src, mask.clone(), out, 15, 41, 5);
  f.write("photo/texture", out);
  seamlessClone(src, background, noArray(), Point(17, 11), out, MIXED_CLONE);
  f.write("photo/cloneAll", out);
  colorChange(src, noArray(), out, 1.4f, 0.8f, 1.2f);
  f.write("photo/changeAll", out);
  illuminationChange(src, noArray(), out, 0.4f, 0.6f);
  f.write("photo/illuminationAll", out);
  textureFlattening(src, noArray(), out, 15, 41, 5);
  f.write("photo/textureAll", out);
  Mat holes = Mat::zeros(src.size(), CV_8U);
  rectangle(holes, Rect(8, 6, 4, 3), Scalar(255), FILLED);
  f.write("photo/holes", holes);
  inpaint(src, holes, out, 2.5, INPAINT_NS);
  f.write("photo/inpaint", out);
  inpaint(src, holes, out, 2.5, INPAINT_TELEA);
  f.write("photo/inpaintTelea", out);
  decolor(src, out, color);
  f.write("photo/decolor", out);
  f.write("photo/boost", color);

  ccm::gammaCorrection(src, out, 1.5);
  f.write("photo/gamma", out);
  edgePreservingFilter(src, out);
  f.write("photo/recursive", out);
  edgePreservingFilter(src, out, NORMCONV_FILTER, 17, 0.32f);
  f.write("photo/edge", out);
  edgePreservingFilter(Mat(50, 50, CV_8UC3, Scalar::all(90)), out, NORMCONV_FILTER, 30);
  f.write("photo/flat", out);
  detailEnhance(src, out);
  f.write("photo/detail", out);
  pencilSketch(src, out, color, 11, 0.12f, 0.04f);
  f.write("photo/sketch", out);
  f.write("photo/sketchColor", color);
  stylization(src, out, 14, 0.27f);
  f.write("photo/style", out);
}

void smallImage(Fixtures &f) {
  Mat gray = Mat_<uchar>({3, 3}, {0, 255, 0, 255, 0, 255, 0, 255, 0});
  Mat color, out;
  cvtColor(gray, color, COLOR_GRAY2BGR);
  f.write("photo/tiny", gray);

  segmentation::IntelligentScissorsMB scissors;
  scissors.applyImage(gray).buildMap({2, 2});
  scissors.getContour({0, 0}, out);
  f.write("photo/tinyPath", out);

  // The border is reflected. Templates can span the whole image many times.
  fastNlMeansDenoising(gray, out, 3, 181, 3);
  f.write("photo/tinyDenoised", out);
  fastNlMeansDenoisingColored(color, out, 3, 3, 127, 3);
  f.write("photo/tinyColored", out);
  fastNlMeansDenoisingColoredMulti(std::vector<Mat>{color}, out, 0, 1, 3, 3, 127, 3);
  f.write("photo/tinyMulti", out);

  edgePreservingFilter(color, out, RECURS_FILTER, 0);
  CV_Assert(norm(out, color, NORM_INF) == 0);
  f.write("photo/tinyRecursive", out);
  edgePreservingFilter(color, out, NORMCONV_FILTER, 0.1f);
  f.write("photo/tinyNormalized", out);
  edgePreservingFilter(color.row(0), out, NORMCONV_FILTER, 0.1f);
  f.write("photo/tinyRow", out);
}

void contour(Fixtures &f, const Mat &src) {
  segmentation::IntelligentScissorsMB scissors;
  const Point start(2, 4), end(19, 16);
  scissors.setWeights(0.42f, 0.25f, 0.33f).setGradientMagnitudeMaxLimit(130)
          .setEdgeFeatureZeroCrossingParameters(4).applyImage(src);
  Mat path;
  scissors.buildMap(start);
  scissors.getContour(end, path);
  f.write("photo/zeroCrossing", path);
  scissors.setEdgeFeatureCannyParameters(18, 63, 3, true).applyImage(src);
  scissors.buildMap(start);
  scissors.getContour(end, path, true);
  f.write("photo/canny", path);

  Mat edges(src.size(), CV_8U, Scalar(1));
  line(edges, start, end, Scalar(0));
  Mat direction(src.size(), CV_32FC2, Scalar(0, 1));
  Mat magnitude(src.size(), CV_32FC1, Scalar(0.5));
  scissors.applyImageFeatures(edges, direction, magnitude);
  scissors.buildMap(start);
  scissors.getContour(end, path);
  f.write("photo/contour", path);
}

void chromatic(Fixtures &f, const Mat &src, const Mat &gray) {
  const std::string yaml = R"(%YAML:1.0
image_width: 24
image_height: 20
red_channel: { coeffs_x: [0.5, 0., 0.25], coeffs_y: [-0.25, 0., 0.] }
blue_channel: { coeffs_x: [-0.5, 0., 0.], coeffs_y: [0.75, 0.125, 0.] }
)";
  text(f, "photo/calibration", yaml);
  FileStorage file(yaml, FileStorage::READ | FileStorage::MEMORY);
  Mat coefficients, out;
  Size size;
  int degree;
  loadChromaticAberrationParams(file.root(), coefficients, size, degree);
  f.write("photo/coefficients", coefficients);
  numbers(f, "photo/model", {double(size.width), double(size.height), double(degree)});
  correctChromaticAberration(src, coefficients, out, size, degree);
  f.write("photo/aberration", out);
  correctChromaticAberration(gray, coefficients, out, size, degree, COLOR_BayerBG2BGR);
  f.write("photo/bayer", out);
}

}  // namespace

void photo(Fixtures &f) {
  smallImage(f);
  const Mat src = f.scene(Rect(6, 5, 24, 20)).clone();
  Mat gray;
  cvtColor(src, gray, COLOR_BGR2GRAY);
  f.write("photo/input", src);
  f.write("photo/gray", gray);
  denoise(f, src, gray);
  edits(f, src);
  contour(f, src);
  chromatic(f, src, gray);
  numbers(f, "photo/options", {ccm::CCM_LINEAR, ccm::INITIAL_METHOD_LEAST_SQUARE, ccm::COLORCHECKER_MACBETH,
                                ccm::COLOR_SPACE_SRGBL, ccm::LINEARIZATION_GAMMA, ccm::DISTANCE_RGBL,
                                INPAINT_NS, LDR_SIZE, MIXED_CLONE, NORMCONV_FILTER,
                                ccm::DISTANCE_CMC_1TO1, ccm::DISTANCE_CMC_2TO1});
}

}  // namespace generated
