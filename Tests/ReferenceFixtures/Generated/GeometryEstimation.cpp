#include "CameraFixtures.hpp"

#include <opencv2/geometry.hpp>

namespace generated {

static void planar(const CameraFixtures &out, const cv::UsacParams &params) {
  cv::Mat source = cv::Mat_<float>({10, 2}, {0, 0, 2, 1, 4, -2, 3, 5, 6, 8, 3, 7, 9, 0, -3, 1, 2, 9, 11, 6});
  cv::Mat target = source.clone(), shifted = source.clone();
  for (int i = 0; i < source.rows; ++i) {
    const float x = source.at<float>(i, 0), y = source.at<float>(i, 1);
    target.at<float>(i, 0) = 1.25f * x - 0.5f * y + 3;
    target.at<float>(i, 1) = 0.5f * x + 1.25f * y - 2;
    shifted.at<float>(i, 0) = x + 1.5f;
    shifted.at<float>(i, 1) = y - 3.25f;
  }
  target.at<float>(3, 0) = -12;
  shifted.at<float>(7, 1) = 20;
  out.write("from", source);
  out.write("to", target);
  out.write("shifted", shifted);
  cv::Mat result, mask;
  cv::setRNGSeed(983);
  result = cv::estimateAffine2D(source, target, mask, cv::RANSAC, 0.2, 120, 0.98, 3);
  out.write("fit2D", result);
  out.write("fitMask", mask);
  result = cv::estimateAffine2D(source, target, mask, params);
  out.write("affineUsac", result);
  out.write("affineUsacMask", mask);
  result = cv::estimateAffinePartial2D(source, target, mask);
  out.write("partial", result);
  out.write("partialMask", mask);
  const auto offset = cv::estimateTranslation2D(source, shifted, mask, cv::RANSAC, 0.4);
  out.values("offset", {offset[0], offset[1]});
  out.write("offsetMask", mask);
  result = cv::findHomography(source, target, cv::RANSAC, 0.25, mask, 250, 0.97);
  out.write("homography", result);
  out.write("homographyMask", mask);
  result = cv::findHomography(source, target, mask, params);
  out.write("homographyUsac", result);
  out.write("homographyUsacMask", mask);

  const cv::Mat h = cv::Mat_<double>({3, 3}, {1, 0.02, 0.15, -0.01, 1, 0.04, 0.03, -0.02, 1.08});
  const cv::Mat k = cv::Mat::eye(3, 3, CV_64F);
  std::vector<cv::Mat> rotations, translations, normals;
  const int count = cv::decomposeHomographyMat(h, k, rotations, translations, normals);
  out.write("planarH", h);
  out.write("identity", k);
  out.values("decompositions", {double(count)});
  out.views("homographyR", rotations);
  out.views("homographyT", translations);
  out.views("homographyN", normals);
  cv::Mat before = source.reshape(2, source.rows) * 0.05, after;
  cv::perspectiveTransform(before, after, h);
  out.write("before", before);
  out.write("after", after);
  cv::filterHomographyDecompByVisibleRefpoints(rotations, normals, before, after, result, mask);
  out.write("visible", result);
  cv::convertPointsToHomogeneous(source, result, CV_64F);
  out.write("homogeneous", result);
  result.at<cv::Vec3d>(3, 0)[2] = 2.5;
  result.at<cv::Vec3d>(6, 0)[2] = 0;
  out.write("weighted", result);
  cv::Mat cartesian;
  cv::convertPointsFromHomogeneous(result, cartesian);
  out.write("cartesian", cartesian);
}

static void spatial(const CameraFixtures &out) {
  const cv::Mat src = cv::Mat_<double>({8, 3}, {0, 0, 0, 1, 2, 3, 1, -3, 2, -2, 0, 4,
                                               3, 1, -1, 4, 2, 2, 4, 3, -3, -1, -2, 1});
  cv::Mat dst = src.clone(), shift = src.clone();
  for (int i = 0; i < src.rows; ++i) {
    dst.at<double>(i, 0) = -1.5 * src.at<double>(i, 0) + 2;
    dst.at<double>(i, 1) = 1.5 * src.at<double>(i, 1) - 0.5;
    dst.at<double>(i, 2) = 1.5 * src.at<double>(i, 2) + 3;
    shift.at<double>(i, 0) += 2;
    shift.at<double>(i, 1) -= 0.5;
    shift.at<double>(i, 2) += 3;
  }
  shift.at<double>(1, 1) = 19;
  out.write("source3D", src);
  out.write("reflected", dst);
  out.write("shifted3D", shift);
  cv::Mat fit, inliers;
  double scale;
  out.write("similarity", cv::estimateAffine3D(src, dst, &scale, false));
  out.write("unitScale", cv::estimateAffine3D(src, dst, nullptr, false));
  out.write("properRotation", cv::estimateAffine3D(src, dst));
  cv::setRNGSeed(469);
  const bool affine = cv::estimateAffine3D(src, dst, fit, inliers, 0.3, 0.95);
  out.write("fit3D", fit);
  out.write("fit3DMask", inliers);
  const bool translated = cv::estimateTranslation3D(src, shift, fit, inliers);
  out.write("translation3D", fit);
  out.write("translation3DMask", inliers);
  out.values("spatial", {scale, double(affine), double(translated)});
}

static void noSpatialConsensus(const CameraFixtures &out) {
  // Every four points are collinear, and all six displacements differ.
  const cv::Mat line = cv::Mat_<float>({6, 3}, {0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0, 5, 0, 0});
  const cv::Mat stretched = line * 2;
  cv::Mat a, t, inliers = cv::Mat::zeros(line.rows, 1, CV_8U);
  cv::setRNGSeed(522);
  const bool affine = cv::estimateAffine3D(line, stretched, a, inliers);
  out.write("noAffineInliers", inliers);
  inliers.setZero();
  const bool translated = cv::estimateTranslation3D(line, stretched, t, inliers, 0.1);
  out.write("noTranslationInliers", inliers);
  out.values("noSpatialConsensus", {double(affine), double(a.empty()), double(translated), double(t.empty())});
}

void geometryEstimation(Fixtures &f) {
  const CameraFixtures out{f, "geometry/"};
  cv::UsacParams params;
  out.values("usacDefaults", {params.confidence, double(params.isParallel), double(params.loIterations),
                              double(params.loMethod), double(params.loSampleSize), double(params.maxIterations),
                              double(params.neighborsSearch), double(params.randomGeneratorState), double(params.sampler),
                              double(params.score), params.threshold, double(params.final_polisher),
                              double(params.final_polisher_iterations)});
  params.randomGeneratorState = 914;
  params.threshold = 0.25;
  params.maxIterations = 300;
  params.confidence = 0.96;
  planar(out, params);
  spatial(out);
  noSpatialConsensus(out);
}

}  // namespace generated
