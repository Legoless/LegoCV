#include "Bindings.hpp"

#include <opencv2/core/ocl.hpp>
#include <opencv2/core/optim.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/imgproc.hpp>

namespace generated {
namespace {

void codes(Fixtures &f) {
  using namespace cv;
  using Device = ocl::Device;
  numbers(f, "values/coreCodes", {
      DECOMP_SVD, NORM_L1, CMP_GE, GEMM_2_T, DFT_SCALE, BORDER_REFLECT, Error::StsBackTrace, DATA_LAYOUT_NCHW,
      Device::TYPE_GPU, Device::FP_INF_NAN, Device::EXEC_NATIVE_KERNEL, Device::READ_WRITE_CACHE,
      Device::LOCAL_IS_GLOBAL, Device::VENDOR_AMD, SOLVELP_UNBOUNDED, FileStorage::APPEND,
      FileStorage::NAME_EXPECTED, FileNode::REAL, TermCriteria::EPS, ALGO_HINT_ACCURATE,
      utils::logging::LOG_LEVEL_FATAL, SORT_DESCENDING, COVAR_USE_AVG, REDUCE_AVG, ROTATE_180, PCA::DATA_AS_COL,
      SVD::NO_UV, KMEANS_PP_CENTERS, Formatter::FMT_CSV});
  numbers(f, "values/imageCodes", {
      FILTER_SCHARR, MORPH_DILATE, MORPH_CROSS, INTER_CUBIC, INTER_TAB_SIZE, DIST_MASK_5,
      THRESH_TRUNC, ADAPTIVE_THRESH_GAUSSIAN_C, GC_PR_BGD, GC_INIT_WITH_MASK, DIST_LABEL_PIXEL, FLOODFILL_MASK_ONLY,
      ALPHA_COMPOSITE_SOURCE, CC_STAT_WIDTH, CCL_GRANA, RETR_CCOMP, CHAIN_APPROX_SIMPLE, CONTOURS_MATCH_I2,
      HOUGH_PROBABILISTIC, HISTCMP_INTERSECT, LSD_REFINE_ADV, COLOR_BGRA2BGR, LINE_4, FONT_HERSHEY_DUPLEX,
      MARKER_STAR, PROJ_SPHERICAL_EQRECT, TM_CCORR, COLORMAP_BONE, PUT_TEXT_ALIGN_RIGHT});
}

template <class Vector>
void append(std::vector<double> &values, const Vector &v) {
  values.insert(values.end(), std::begin(v.val), std::end(v.val));
}

void fixedSizeValues(Fixtures &f) {
  using namespace cv;
  std::vector<double> values;
  append(values, Scalar::all(-1.75));
  append(values, Vec2i::all(7));
  append(values, Vec3i::all(-8));
  append(values, Vec4i::all(26));
  append(values, Vec2f::all(0.5f));
  append(values, Vec3f::all(-2.25f));
  append(values, Vec4f::all(4.5f));
  append(values, Vec6f::all(6.75f));
  append(values, Vec2d::all(7.5));
  append(values, Vec3d::all(-8.125));
  append(values, Vec4d::all(9.25));
  numbers(f, "values/repeated", values);
  values.clear();
  append(values, Vec2i(-3, 5));
  append(values, Vec3i(7, 9, -11));
  append(values, Vec4i(13, -15, 17, 19));
  append(values, Vec2f(2.5f, -3.25f));
  append(values, Vec3f(4.75f, 5, 6));
  append(values, Vec4f(7, 8, 9, -10.5f));
  append(values, Vec6f(11, 12, 13, 14, 15, 16));
  append(values, Vec2d(0.125, -0.75));
  append(values, Vec3d(17, 18, 19));
  append(values, Vec4d(-20, 21, 22, 23));
  numbers(f, "values/vectors", values);
  values.clear();
  append(values, Matx33f(-1, 2, 3, 4, 5.25f, 6, 7, 8, 9));
  append(values, Matx33d(2, 4, 6, 8, 10, 12, 14, 16, -18.125));
  append(values, Matx44d(7, 3, -2, 6, 1, 8, 5, 9, 0, 4, 12, -1, 11, 10, 13, 0.25));
  numbers(f, "values/matrices", values);
}

}  // namespace

void coreValues(Fixtures &f) {
  using namespace cv;
  codes(f);
  fixedSizeValues(f);
  const Point3i a(7, -5, 3);
  const Point3f b(1.5f, -0.25f, 3.75f);
  const Point3d c(-11.25, 4.125, 6.75);
  const Size2d size(10.5, 7.25);
  const Rect2f rect(1.5f, 0.25f, 9.5f, 5.75f);
  const RotatedRect zero, box({2, 3}, {2, 8}, {11, 8});
  numbers(f, "values/coordinates", {double(a.x), double(a.y), double(a.z), b.x, b.y, b.z, c.x, c.y, c.z,
                                     size.width, size.height, rect.x, rect.y, rect.width, rect.height,
                                     zero.center.x, zero.center.y, zero.size.width, zero.size.height, zero.angle,
                                     box.center.x, box.center.y, box.size.width, box.size.height, box.angle});
  const KeyPoint key;
  const DMatch noMatch, match(7, 11, 1.75f);
  numbers(f, "values/defaults", {key.pt.x, key.pt.y, key.size, key.angle, key.response, double(key.octave),
                                 double(key.class_id), double(noMatch.queryIdx), double(noMatch.trainIdx),
                                 double(noMatch.imgIdx), noMatch.distance, double(match.queryIdx),
                                 double(match.trainIdx), double(match.imgIdx), match.distance});
}

}  // namespace generated
