#include "Bindings.hpp"

namespace generated {
namespace {

void arithmeticOperands(Fixtures &f) {
  using namespace cv;
  // Padded, unequal operands. Each scalar lane has a different value.
  const Mat a = f.scene(Rect(3, 2, 5, 3)), b = f.scene(Rect(8, 3, 5, 3));
  const Scalar s(2, 5, 11, 7);
  Mat dst;
  add(a, b, dst, noArray(), CV_16S);
  f.write("core/addMatrices", dst);
  subtract(a, s, dst, noArray(), CV_16S);
  f.write("core/subtractScalar", dst);
  subtract(s, a, dst, noArray(), CV_16S);
  f.write("core/fromScalar", dst);
  multiply(a, b, dst, 0.25, CV_32F);
  f.write("core/product", dst);
  multiply(a, s, dst, 1.5, CV_64F);
  f.write("core/scaledProduct", dst);
  multiply(s, b, dst);
  f.write("core/saturatedProduct", dst);
  divide(a, b, dst, 3.5, CV_32F);
  f.write("core/ratio", dst);
  divide(a, s, dst, 0.5, CV_32F);
  f.write("core/divisor", dst);
  divide(s, b, dst, 4, CV_32F);
  f.write("core/dividend", dst);
  divide(13., b, dst, CV_32F);
  f.write("core/reciprocal", dst);
  divide(13., s, dst);
  f.write("core/scalarReciprocal", dst);
  scaleAdd(a, 2, b, dst);
  f.write("core/scaleAdd", dst);
  addWeighted(a, -0.5, b, 1.25, 9, dst, CV_32F);
  f.write("core/weighted", dst);
  convertScaleAbs(a, dst, -3, 47);
  f.write("core/absolute", dst);

  Mat lut(1, 256, CV_16UC3);
  for (int i = 0; i < 256; ++i) lut.at<Vec3w>(0, i) = Vec3w(i * 5, i + 263, 1023 - i);
  LUT(a, lut, dst);
  f.write("core/lookedUp", dst);
  absdiff(a, b, dst);
  f.write("core/difference", dst);
  absdiff(a, s, dst);
  f.write("core/rightDifference", dst);
  absdiff(s, b, dst);
  f.write("core/leftDifference", dst);
  min(a, b, dst);
  f.write("core/minimum", dst);
  max(a, b, dst);
  f.write("core/maximum", dst);
  min(a, Scalar(12, 14, 17), dst);
  f.write("core/capped", dst);
  max(a, Scalar(18, 8, 11), dst);
  f.write("core/floor", dst);
  compare(a, b, dst, CMP_LT);
  f.write("core/comparison", dst);
  inRange(a, Scalar(10, 4, 8), Scalar(19, 16, 20), dst);
  f.write("core/scalarBounds", dst);
  inRange(f.scene(Rect(5, 2, 5, 3)), a, b, dst);
  f.write("core/arrayBounds", dst);
}

void channels(Fixtures &f) {
  using namespace cv;
  const Mat src = f.scene(Rect(3, 2, 5, 3));
  const Mat mask = Mat_<uchar>({3, 5}, {0, 0, 2, 1, 0, 0, 3, 0, 0, 1, 2, 3, 0, 4, 0});
  const Scalar bits(5, 23, 11);
  Mat andBits, orBits, xorBits;
  bitwise_and(src, bits, andBits, mask);
  bitwise_or(src, bits, orBits, mask);
  bitwise_xor(src, bits, xorBits, mask);
  f.write("core/freshAnd", andBits);
  f.write("core/freshOr", orBits);
  f.write("core/freshXor", xorBits);
  Mat dst(3, 5, CV_8UC3, Scalar(57, 91, 77));
  bitwise_and(src, bits, dst, mask);
  f.write("core/and", dst);
  bitwise_or(src, bits, dst, mask);
  f.write("core/or", dst);
  bitwise_xor(src, bits, dst, mask);
  f.write("core/xor", dst);
  insertChannel(mask, dst, 1);
  f.write("core/inserted", dst);
  extractChannel(src, dst, 2);
  f.write("core/extracted", dst);
  std::vector<Point> locations;
  findNonZero(mask, locations);
  f.write("core/nonzero", Mat(locations, true));
  const Scalar m = mean(src, mask), total = sum(src);
  std::vector<double> avg, sd;
  meanStdDev(src, avg, sd, mask);
  numbers(f, "math/masked", {double(hasNonZero(mask)), double(countNonZero(mask)),
                              m[0], m[1], m[2], m[3], total[0], total[1], total[2], total[3],
                              avg[0], avg[1], avg[2], sd[0], sd[1], sd[2], norm(src, NORM_L1, mask),
                              PSNR(src, f.scene(Rect(8, 3, 5, 3)), 211)});
  copyMakeBorder(src, dst, 2, 1, 3, 0, BORDER_REFLECT_101 | BORDER_ISOLATED);
  f.write("core/reflected", dst);
  numbers(f, "math/borders", {double(borderInterpolate(-3, 7, BORDER_WRAP)),
                               double(borderInterpolate(12, 5, BORDER_REFLECT_101)),
                               double(borderInterpolate(14, 6, BORDER_CONSTANT))});
}

void elementary(Fixtures &f) {
  using namespace cv;
  const Mat x = Mat_<double>({2, 3}, {0.25, 1.75, 2, 2.5, 3.25, 4.5});
  const Mat y = Mat_<double>({2, 3}, {-1.25, 0.5, 0, 4, -2, 3});
  Mat r, s;
  sqrt(x, r);
  f.write("core/sqrt", r);
  pow(x, 1.5, r);
  f.write("core/pow", r);
  exp(y, r);
  f.write("core/exp", r);
  log(x, r);
  f.write("core/log", r);
  cartToPolar(x, y, r, s, true);
  f.write("core/radii", r);
  f.write("core/degrees", s);
  Mat horizontal, vertical;
  polarToCart(r, s, horizontal, vertical, true);
  f.write("core/horizontal", horizontal);
  f.write("core/vertical", vertical);
  magnitude(x, y, r);
  f.write("core/magnitude", r);
  phase(x, y, s);
  f.write("core/phase", s);
  Point pos;
  const bool inBounds = checkRange(y, true, &pos, -1.5, 4);
  numbers(f, "math/range", {double(inBounds), double(pos.x), double(pos.y), fastAtan2(-5.f, 3.f), cubeRoot(-125.f)});
  Mat values = Mat_<float>({2, 4}, {1, NAN, 0, -INFINITY, 2, INFINITY, -7, NAN});
  finiteMask(values, r);
  f.write("core/finite", r);
  Mat invalid = Mat_<float>({2, 3}, {-5, NAN, 12, 0, 1, NAN});
  patchNaNs(invalid, -13.25);
  f.write("core/patched", invalid);
}

}  // namespace

void arithmetic(Fixtures &f) {
  arithmeticOperands(f);
  channels(f);
  elementary(f);
}

}  // namespace generated
