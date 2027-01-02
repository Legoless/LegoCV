#include "Bindings.hpp"

#include <opencv2/imgproc.hpp>

namespace generated {

// OpenCV 5.1.0's integer shortcuts can write through the mask. Obtain the
// thresholded pixels independently, then let copyTo select which ones change.
static void thresholdLimits(Fixtures &f) {
  using namespace cv;
  const Mat mask = Mat_<uchar>({2, 3}, {0, 1, 0, 3, 1, 0});
  std::vector<double> results;
  for (int depth : {CV_8U, CV_16U, CV_16S}) {
    const int low = depth == CV_16S ? -32768 : 0;
    const int high = depth == CV_8U ? 255 : depth == CV_16U ? 65535 : 32767;
    for (int channels : {1, 3}) {
      Mat bytes(2, 3, CV_8UC(channels)), src;
      for (int i = 0; i < 6 * channels; ++i) bytes.ptr()[i] = static_cast<uchar>(10 + 6 * i);
      bytes.convertTo(src, depth);
      for (int mode : {THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV}) {
        for (double level : {low - 0.25, double(low), 43.75, high - 0.25, double(high), high + 1.0}) {
          Mat pixels, dst(2, 3, src.type(), Scalar::all(44)), values;
          results.push_back(threshold(src, pixels, level, 202, mode));
          pixels.copyTo(dst, mask);
          dst.reshape(1, 1).convertTo(values, CV_64F);
          results.insert(results.end(), values.ptr<double>(), values.ptr<double>() + values.total());
        }
      }
    }
  }
  numbers(f, "flags/thresholdLimits", results);
}

void outputFlags(Fixtures &f) {
  using namespace cv;
  thresholdLimits(f);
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

  // The initial horizontal split is a local minimum. A restart can separate the two columns.
  const Mat groups = Mat_<float>({4, 2}, {1, -2, 17, -2, 1, 2, 17, 2});
  const Mat horizontal = Mat_<int>({4, 1}, {0, 0, 1, 1});
  const TermCriteria stop(TermCriteria::COUNT, 8, 0);
  const int flags = KMEANS_USE_INITIAL_LABELS | KMEANS_PP_CENTERS;
  const auto saved = theRNG().state;
  setRNGSeed(617);
  labels = horizontal.clone();
  const double initial = kmeans(groups, 2, labels, stop, 1, flags, centers);
  labels = horizontal.clone();
  const double best = kmeans(groups, 2, labels, stop, 4, flags, centers);
  theRNG().state = saved;
  CV_Assert(best < initial);
  numbers(f, "flags/attempts", {initial, best});
  f.write("core/restartedLabels", labels);
  f.write("core/restartedCenters", centers);

  Mat mean = Mat_<float>({1, 2}, {1.5f, -2}), covariance;
  calcCovarMatrix(samples, covariance, mean, COVAR_ROWS | COVAR_NORMAL | COVAR_USE_AVG, CV_64F);
  f.write("core/seededMean", mean);
  f.write("core/seededCovariance", covariance);
}

}  // namespace generated
