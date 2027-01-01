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
  Mat other = Mat_<short>({1, 3}, {11, -9, 5});
  threshold(input, other, 0, 143, dry);
  f.write("imgproc/dryRunOtherSize", other);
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
  // One row of two-channel points has five samples too. Reverse the initial cluster numbering.
  Mat rowLabels = Mat_<int>({1, 5}, {1, 0, 1, 0, 0});
  const double rowCompactness = kmeans(samples.reshape(2, 1), 2, rowLabels, TermCriteria(TermCriteria::COUNT, 8, 0),
                                       1, KMEANS_USE_INITIAL_LABELS, centers);
  f.write("core/seededRowLabels", rowLabels);
  f.write("core/seededRowCenters", centers);
  numbers(f, "flags/compactness", {compactness, rowCompactness});
  Mat mean = Mat_<float>({1, 2}, {1.5f, -2}), covariance;
  calcCovarMatrix(samples, covariance, mean, COVAR_ROWS | COVAR_NORMAL | COVAR_USE_AVG, CV_64F);
  f.write("core/seededMean", mean);
  f.write("core/seededCovariance", covariance);
}

}  // namespace generated
