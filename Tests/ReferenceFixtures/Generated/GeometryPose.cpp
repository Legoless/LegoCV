#include "CameraFixtures.hpp"

#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>

namespace generated {

struct PoseScene {
  const cv::Mat k = cv::Mat_<double>({3, 3}, {180, 0, 86, 0, 168, 69, 0, 0, 1});
  const cv::Mat d = cv::Mat_<double>({4, 1}, {-0.03, 0.008, -0.0004, 0.0007});
  const cv::Mat r = cv::Mat_<double>({3, 1}, {0.17, -0.09, 0.06});
  const cv::Mat t = cv::Mat_<double>({3, 1}, {0.25, -0.17, 5.2});
  const cv::Mat points = cv::Mat_<cv::Vec3d>({12, 1}, {
      {-1, -0.5, 0.3}, {0.8, 0.25, -0.6}, {-0.35, 1.1, 0.8}, {1.4, -0.4, 1.2},
      {0.3, -1.2, 0.1}, {-1.3, 0.8, -0.3}, {0.6, 0.7, 0.6}, {0.9, -0.9, -0.7},
      {-0.7, -0.3, 1.5}, {-1, 1.3, 0.7}, {1.1, 1.05, 0.2}, {0.4, 0.15, 1.3}});
};

static void derivatives(const CameraFixtures &out, const PoseScene &s) {
  cv::Mat rotation, jacobian;
  cv::Rodrigues(s.r, rotation, jacobian);
  out.write("rodrigues", rotation);
  out.write("rodriguesJ", jacobian);
  cv::Mat camera = s.k * rotation, projection;
  cv::hconcat(camera, s.k * s.t, projection);
  out.write("cameraRotation", camera);
  out.write("projection", projection);
  cv::Mat k, q, x, y, z, center, angles;
  const auto euler = cv::RQDecomp3x3(camera, k, q, x, y, z);
  out.values("rqEuler", {euler[0], euler[1], euler[2]});
  out.write("rqK", k);
  out.write("rqQ", q);
  out.write("rqX", x);
  out.write("rqY", y);
  out.write("rqZ", z);
  cv::decomposeProjectionMatrix(projection, k, q, center, x, y, z, angles);
  out.write("decomposedK", k);
  out.write("decomposedR", q);
  out.write("decomposedT", center);
  out.write("decomposedX", x);
  out.write("decomposedY", y);
  out.write("decomposedZ", z);
  out.write("decomposedAngles", angles);
  cv::Mat a, b;
  cv::matMulDeriv(s.k, s.t, a, b);
  out.write("derivativeA", a);
  out.write("derivativeB", b);
  const cv::Mat r2 = cv::Mat_<double>({3, 1}, {0.02, 0.07, -0.12});
  const cv::Mat t2 = cv::Mat_<double>({3, 1}, {0.3, -0.25, 0.1});
  cv::Mat r, t, rr1, rt1, rr2, rt2, tr1, tt1, tr2, tt2;
  cv::composeRT(s.r, s.t, r2, t2, r, t, rr1, rt1, rr2, rt2, tr1, tt1, tr2, tt2);
  out.write("composedR", r);
  out.write("composedT", t);
  out.views("composedDerivatives", {rr1, rt1, rr2, rt2, tr1, tt1, tr2, tt2});
}

static void pinhole(const CameraFixtures &out, const PoseScene &s) {
  cv::Mat image, j, dr, dt, df, dc, dk, object;
  cv::projectPoints(s.points, s.r, s.t, s.k, s.d, image, j);
  out.write("image", image);
  out.write("projectJ", j);
  cv::projectPoints(s.points, s.r, s.t, s.k, s.d, image, dr, dt, df, dc, dk, object, 1.25);
  out.write("fixedAspect", image);
  out.write("dpdr", dr);
  out.write("dpdt", dt);
  out.write("dpdf", df);
  out.write("dpdc", dc);
  out.write("dpdk", dk);
  out.write("dpdo", object);

  double fovX, fovY, focal, aspect;
  cv::Point2d principal;
  cv::calibrationMatrixValues(s.k, {180, 140}, 12, 7, fovX, fovY, focal, principal, aspect);
  out.values("cameraValues", {fovX, fovY, focal, principal.x, principal.y, aspect});
  out.write("recentered", cv::getDefaultNewCameraMatrix(s.k, {191, 157}, true));
  cv::Rect valid;
  out.write("optimal", cv::getOptimalNewCameraMatrix(s.k, s.d, {180, 140}, 0.6, {190, 160}, &valid));
  out.values("optimalROI", {double(valid.x), double(valid.y), double(valid.width), double(valid.height)});
  cv::Mat normal, pixels;
  cv::undistortPoints(image, normal, s.k, s.d);
  cv::undistortImagePoints(image, pixels, s.k, s.d);
  out.write("normalRays", normal);
  out.write("pixels", pixels);
}

static void rectificationMaps(const CameraFixtures &out, const PoseScene &s) {
  const cv::Size size(5, 3);
  cv::Mat rotation;
  cv::Rodrigues(s.r, rotation);
  // OpenCV 5.1 allocates the fractional map but leaves it alone for CV_16SC2.
  cv::Mat first, second = cv::Mat::zeros(size, CV_16U);
  cv::initInverseRectificationMap(s.k, s.d, rotation, s.k, size, CV_16SC2, first, second);
  out.write("inverseCoordinates", first);
  out.write("inverseFractions", second);
  cv::fisheye::initUndistortRectifyMap(s.k, s.d, s.r, s.k, size, CV_32F, first, second);
  out.write("fishMapX", first);
  out.write("fishMapY", second);
}

static void poseSolvers(const CameraFixtures &out, const PoseScene &s) {
  cv::Mat image, r, t, inliers;
  cv::projectPoints(s.points, s.r, s.t, s.k, s.d, image);
  const bool solved = cv::solvePnP(s.points, image, s.k, s.d, r, t);
  out.views("pnp", {r, t});
  std::vector<cv::Mat> rotations, translations;
  const int count = cv::solveP3P(s.points.rowRange(0, 4), image.rowRange(0, 4), s.k, s.d, rotations,
                                 translations, cv::SOLVEPNP_AP3P);
  out.views("p3pR", rotations);
  out.views("p3pT", translations);
  cv::Mat errors;
  // The iterative implementation writes through both nominal InputArrays.
  cv::Mat guessR = s.r.clone(), guessT = s.t.clone();
  const int generic = cv::solvePnPGeneric(s.points, image, s.k, s.d, rotations, translations, true,
                                          cv::SOLVEPNP_ITERATIVE, guessR, guessT, errors);
  out.views("genericR", rotations);
  out.views("genericT", translations);
  out.write("genericError", errors);
  r = s.r + cv::Scalar(0.015);
  t = s.t - cv::Scalar(0.025);
  const cv::TermCriteria steps(cv::TermCriteria::COUNT, 3, 0);
  cv::solvePnPRefineLM(s.points, image, s.k, s.d, r, t, steps);
  out.views("lm", {r, t});
  r = s.r + cv::Scalar(0.015);
  t = s.t - cv::Scalar(0.025);
  cv::solvePnPRefineVVS(s.points, image, s.k, s.d, r, t, steps, 0.75);
  out.views("vvs", {r, t});

  image.at<cv::Vec2d>(7, 0) += cv::Vec2d(24, -31);
  out.write("outlier", image);
  cv::setRNGSeed(713);
  const bool consensus = cv::solvePnPRansac(s.points, image, s.k, s.d, r, t, false, 80, 0.5f, 0.97, inliers);
  out.views("ransac", {r, t});
  out.write("ransacInliers", inliers);
  r = s.r.clone();
  t = s.t.clone();
  const bool seeded = cv::solvePnPRansac(s.points, image, s.k, s.d, r, t, true, 100, 8, 0.99, inliers);
  out.views("seeded", {r, t});
  out.write("seededInliers", inliers);
  cv::UsacParams params;
  params.randomGeneratorState = 35;
  params.threshold = 0.6;
  cv::Mat camera = s.k.clone();
  const bool usac = cv::solvePnPRansac(s.points, image, camera, s.d, r, t, inliers, params);
  out.views("usac", {r, t});
  out.write("usacInliers", inliers);
  out.write("usacCamera", camera);
  out.values("solvers", {double(solved), double(count), double(generic), double(consensus), double(seeded), double(usac)});
}

static void threePointEstimates(const CameraFixtures &out, const PoseScene &s) {
  const cv::Mat world = s.points.rowRange(0, 3);
  const cv::Mat guessR = cv::Mat_<double>({3, 1}, {0.20, -0.11, 0.04});
  const cv::Mat guessT = cv::Mat_<double>({3, 1}, {0.23, -0.12, 5.0});
  out.write("minimalWorld", world);
  out.write("minimalGuessR", guessR);
  out.write("minimalGuessT", guessT);
  cv::Mat image, errors, r = guessR.clone(), t = guessT.clone();
  cv::projectPoints(world, s.r, s.t, s.k, s.d, image);
  out.write("minimalImage", image);
  std::vector<cv::Mat> rotations, translations;
  const int count = cv::solvePnPGeneric(world, image, s.k, s.d, rotations, translations, true, cv::SOLVEPNP_ITERATIVE,
                                       r, t, errors);
  out.views("minimalGenericR", rotations);
  out.views("minimalGenericT", translations);
  out.write("minimalGenericError", errors);
  cv::fisheye::projectPoints(world, image, s.r, s.t, s.k, s.d);
  out.write("minimalFishImage", image);
  r = guessR.clone();
  t = guessT.clone();
  const bool solved = cv::fisheye::solvePnP(world, image, s.k, s.d, r, t, true);
  out.views("minimalFisheye", {r, t});
  out.values("minimalSolvers", {double(count), double(solved)});
}

static void noPose(const CameraFixtures &out, const PoseScene &s) {
  const cv::Mat world = cv::Mat::zeros(6, 1, CV_32FC3);
  const cv::Mat image = cv::Mat::zeros(6, 1, CV_32FC2);
  cv::setRNGSeed(713);
  cv::Mat r, t, inliers;
  const bool pinhole = cv::solvePnPRansac(world, image, s.k, s.d, r, t, false, 1, 8, 0.99, inliers, cv::SOLVEPNP_P3P);
  const bool empty = inliers.empty();
  const bool fish = cv::fisheye::solvePnPRansac(world, image, s.k, s.d, r, t, false, 1, 8, 0.99, inliers, cv::SOLVEPNP_P3P);
  // There is no pose. OpenCV 5.1 can assign uninitialized temporary vectors here.
  // Only the status and the empty inlier set are defined for an unseeded call.
  out.values("noPose", {double(pinhole), double(empty), double(fish), double(inliers.empty())});
  r = s.r.clone();
  t = s.t.clone();
  const bool seeded = cv::solvePnPRansac(world, image, s.k, s.d, r, t, true, 1, 8, 0.99, inliers, cv::SOLVEPNP_P3P);
  out.values("noPoseSeeded", {double(seeded), double(inliers.empty())});
  out.views("unsolvedEstimate", {r, t});
  r = s.r.clone();
  t = s.t.clone();
  const bool fishSeeded = cv::fisheye::solvePnPRansac(world, image, s.k, s.d, r, t, true, 1, 8, 0.99, inliers,
                                                       cv::SOLVEPNP_P3P);
  out.values("noFishPoseSeeded", {double(fishSeeded), double(inliers.empty())});
  out.views("unsolvedFishEstimate", {r, t});
}

static void fisheye(const CameraFixtures &out, const PoseScene &s) {
  cv::Mat image, j, normal, pixels, r, t, inliers;
  cv::fisheye::projectPoints(s.points, image, s.r, s.t, s.k, s.d, 0, j);
  out.write("fishImage", image);
  out.write("fishJ", j);
  cv::fisheye::undistortPoints(image, normal, s.k, s.d);
  out.write("fishRays", normal);
  cv::fisheye::distortPoints(normal, pixels, s.k, s.d, 0.03);
  out.write("fishDistorted", pixels);
  const cv::Mat sourceK = cv::Mat_<double>({3, 3}, {151, 0, 78, 0, 160, 63, 0, 0, 1});
  out.write("sourceK", sourceK);
  cv::fisheye::distortPoints(image, pixels, sourceK, s.k, s.d);
  out.write("fishReprojected", pixels);
  cv::Mat corrected;
  cv::fisheye::estimateNewCameraMatrixForUndistortRectify(s.k, s.d, {180, 140}, s.r, corrected, 0.35, {150, 100}, 1.2);
  out.write("fishCamera", corrected);
  const bool solved = cv::fisheye::solvePnP(s.points, image, s.k, s.d, r, t);
  out.views("fishPose", {r, t});
  r = s.r.clone();
  t = s.t.clone();
  const bool seeded = cv::fisheye::solvePnP(s.points, image, s.k, s.d, r, t, true);
  out.views("fishGuess", {r, t});
  image.at<cv::Vec2d>(2, 0) += cv::Vec2d(25, 15);
  out.write("fishOutlier", image);
  cv::setRNGSeed(123);
  const bool robust = cv::fisheye::solvePnPRansac(s.points, image, s.k, s.d, r, t, false, 100, 8, 0.99, inliers);
  out.views("fishRansac", {r, t});
  out.write("fishInliers", inliers);
  r = s.r.clone();
  t = s.t.clone();
  const bool refined = cv::fisheye::solvePnPRansac(s.points, image, s.k, s.d, r, t, true, 90, 0.8f, 0.98, inliers);
  out.views("fishSeeded", {r, t});
  out.write("fishSeededInliers", inliers);
  out.values("fishSolvers", {double(solved), double(seeded), double(robust), double(refined)});
}

void geometryPose(Fixtures &f) {
  const CameraFixtures out{f, "geometry/"};
  const PoseScene scene;
  out.write("k", scene.k);
  out.write("distortion", scene.d);
  out.write("r", scene.r);
  out.write("t", scene.t);
  out.write("world", scene.points);
  derivatives(out, scene);
  pinhole(out, scene);
  rectificationMaps(out, scene);
  poseSolvers(out, scene);
  threePointEstimates(out, scene);
  noPose(out, scene);
  fisheye(out, scene);

  // With only three points the iterative solver requires a nonempty initial pose.
  const cv::Mat world = cv::Mat_<double>({3, 3}, {0, 0, 0, 1, 0, 1, 0, 2, -1});
  const cv::Mat image = cv::Mat_<double>({3, 2}, {31, 21, 51, 21, 31, 69});
  const cv::Mat camera = cv::Mat_<double>({3, 3}, {120, 0, 31, 0, 96, 21, 0, 0, 1});
  cv::Mat r = cv::Mat_<double>({3, 1}, {0.01, 0, 0});
  cv::Mat t = cv::Mat_<double>({3, 1}, {0.1, 0, 4.9});
  const bool solved = cv::solvePnP(world, image, camera, cv::noArray(), r, t, true);
  numbers(f, "geometry/initialPose", {double(solved)});
  f.write("Generated/geometry/initialRotation", r);
  f.write("Generated/geometry/initialTranslation", t);
}

}  // namespace generated
