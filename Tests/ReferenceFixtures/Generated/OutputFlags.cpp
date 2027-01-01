#include "Bindings.hpp"

#include <opencv2/imgproc.hpp>

namespace generated {

void outputFlags(Fixtures &f) {
  using namespace cv;
  const Mat input = Mat_<uchar>({2, 5}, {2, 7, 51, 22, 65, 12, 99, 73, 8, 95});
  const Mat mask = Mat_<uchar>({2, 5}, {0, 3, 0, 1, 0, 1, 0, 1, 2, 0});
  Mat dst(2, 5, CV_8U, Scalar(31)), empty;
  const int dry = THRESH_BINARY | THRESH_OTSU | THRESH_DRYRUN;
  const double level = threshold(input, dst, 0, 143, dry);
  f.write("imgproc/dryRun", dst);
  const double fresh = threshold(input, empty, 0, 143, dry);
  const double partial = thresholdWithMask(input, dst, mask, 29, 151, THRESH_BINARY_INV);
  f.write("imgproc/thresholdMasked", dst);
  const double maskedDry = thresholdWithMask(input, dst, mask, 0, 171, dry);
  f.write("imgproc/thresholdMaskedDry", dst);
  numbers(f, "flags/threshold", {level, fresh, double(empty.empty()), partial, maskedDry});

  const Mat samples = Mat_<float>({5, 2}, {9, 7, -3, 1, 8, 11, -1, 2, -2, 4});
  Mat labels = Mat_<int>({5, 1}, {0, 1, 0, 1, 1}), centers;
  const double compactness = kmeans(samples, 2, labels, TermCriteria(TermCriteria::COUNT, 8, 0),
                                    1, KMEANS_USE_INITIAL_LABELS, centers);
  f.write("core/seededLabels", labels);
  f.write("core/seededCenters", centers);
  numbers(f, "flags/compactness", {compactness});
  Mat mean = Mat_<float>({1, 2}, {1.5f, -2}), covariance;
  calcCovarMatrix(samples, covariance, mean, COVAR_ROWS | COVAR_NORMAL | COVAR_USE_AVG, CV_64F);
  f.write("core/seededMean", mean);
  f.write("core/seededCovariance", covariance);
}

}  // namespace generated
