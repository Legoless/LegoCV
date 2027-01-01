#include "CameraFixtures.hpp"

#include <opencv2/calib.hpp>
#include <opencv2/geometry.hpp>

namespace generated {

using Views = std::vector<cv::Mat>;

struct Rig {
  const cv::Size size{320, 240};
  const cv::Mat k1 = cv::Mat_<double>({3, 3}, {285, 0, 159, 0, 272, 121, 0, 0, 1});
  const cv::Mat k2 = cv::Mat_<double>({3, 3}, {267, 0, 164, 0, 281, 115, 0, 0, 1});
  const cv::Mat d1 = cv::Mat_<double>({5, 1}, {-0.03, 0.006, 0, 0, 0});
  const cv::Mat d2 = cv::Mat_<double>({5, 1}, {0.02, -0.003, 0, 0, 0});
  const cv::Mat f1 = cv::Mat_<double>({4, 1}, {-0.015, 0.003, 0, 0});
  const cv::Mat f2 = cv::Mat_<double>({4, 1}, {0.025, -0.007, 0, 0});
  Views objects, left, right, wideLeft, wideRight;

  Rig() {
    cv::Mat board(1, 20, CV_32FC3);
    for (int i = 0; i < board.cols; ++i)
      board.at<cv::Vec3f>(0, i) = {float(i % 5) * 0.32f, float(i / 5) * 0.32f, 0};
    const cv::Vec3d rotations[] = {{0.21, -0.19, 0.04}, {-0.25, 0.08, 0.12}, {0.13, 0.29, -0.2},
                                   {-0.34, -0.21, 0.07}, {0.06, -0.32, -0.15}, {0.32, 0.16, 0.23}};
    const cv::Vec3d baseline(-0.19, 0.014, 0.018), tilt(0.013, -0.033, 0.01);
    int i = 0;
    for (const auto &rotation : rotations) {
      const cv::Vec3d t(-0.8 + 0.15 * (i % 3), -0.47 - 0.09 * (i % 2), 3.2 + 0.28 * (i % 4));
      cv::Mat r2, t2, a, b, fa, fb;
      cv::composeRT(rotation, t, tilt, baseline, r2, t2);
      cv::projectPoints(board, rotation, t, k1, d1, a);
      cv::projectPoints(board, r2, t2, k2, d2, b);
      cv::fisheye::projectPoints(board, fa, rotation, t, k1, f1);
      cv::fisheye::projectPoints(board, fb, r2, t2, k2, f2);
      a = a.reshape(2, 1);
      b = b.reshape(2, 1);
      // Small, deterministic measurement errors keep the variance estimates nonzero.
      for (int j = 0; j < board.cols; ++j) {
        a.at<cv::Vec2f>(0, j)[0] += 0.012f * ((i * 3 + j) % 5 - 2);
        b.at<cv::Vec2f>(0, j)[1] += 0.009f * ((i + j * 2) % 7 - 3);
      }
      objects.push_back(board);
      left.push_back(a);
      right.push_back(b);
      wideLeft.push_back(fa.reshape(2, 1));
      wideRight.push_back(fb.reshape(2, 1));
      ++i;
    }
  }
};

static void intrinsics(const CameraFixtures &out, const Rig &s) {
  out.write("initial", cv::initCameraMatrix2D(s.objects, s.left, s.size, 0));
  // The Schur solver in 5.1 rejects intrinsic guesses when object points are released.
  const int flags = cv::CALIB_USE_INTRINSIC_GUESS | cv::CALIB_FIX_K2 | cv::CALIB_FIX_K3 |
                    cv::CALIB_ZERO_TANGENT_DIST | cv::CALIB_DISABLE_SCHUR_COMPLEMENT;
  const cv::TermCriteria steps(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 15, 1e-10);
  for (bool release : {false, true}) {
    for (bool detailed : {false, true}) {
      const std::string name = std::string(release ? "released" : "fixed") + (detailed ? "Extended" : "");
      cv::Mat k = s.k1.clone(), d = s.d1.clone(), revised, intr, extr, obj, errors;
      k.at<double>(0, 0) += 4;
      Views rotations, translations;
      double rms;
      if (release && detailed) {
        rms = cv::calibrateCameraRO(s.objects, s.left, s.size, 4, k, d, rotations, translations, revised,
                                    intr, extr, obj, errors, flags, steps);
      } else if (release) {
        rms = cv::calibrateCameraRO(s.objects, s.left, s.size, 4, k, d, rotations, translations, revised, flags, steps);
      } else if (detailed) {
        rms = cv::calibrateCamera(s.objects, s.left, s.size, k, d, rotations, translations, intr, extr, errors, flags, steps);
      } else {
        rms = cv::calibrateCamera(s.objects, s.left, s.size, k, d, rotations, translations, flags, steps);
      }
      out.values(name + "RMS", {rms});
      out.write(name + "K", k);
      out.write(name + "D", d);
      out.views(name + "R", rotations);
      out.views(name + "T", translations);
      if (release) out.write(name + "Board", revised);
      if (detailed) {
        out.write(name + "Intrinsics", intr);
        out.write(name + "Extrinsics", extr);
        out.write(name + "Errors", errors);
        if (release) out.write(name + "Objects", obj);
      }
    }
  }
}

static void pairCalibration(const CameraFixtures &out, const Rig &s) {
  for (const std::string name : {"stereo", "stereoErrors", "stereoExtended", "register", "registerExtended"}) {
    cv::Mat k1 = s.k1.clone(), k2 = s.k2.clone(), d1 = s.d1.clone(), d2 = s.d2.clone();
    cv::Mat r, t, e, fundamental, errors;
    Views rotations, translations;
    double rms;
    if (name == "stereo") {
      rms = cv::stereoCalibrate(s.objects, s.left, s.right, k1, d1, k2, d2, s.size, r, t, e, fundamental);
    } else if (name == "stereoErrors") {
      rms = cv::stereoCalibrate(s.objects, s.left, s.right, k1, d1, k2, d2, s.size, r, t, e, fundamental, errors);
    } else if (name == "stereoExtended") {
      r = cv::Mat::eye(3, 3, CV_64F);
      t = cv::Mat_<double>({3, 1}, {-0.17, 0, 0});
      rms = cv::stereoCalibrate(s.objects, s.left, s.right, k1, d1, k2, d2, s.size, r, t, e, fundamental,
                                rotations, translations, errors, cv::CALIB_FIX_INTRINSIC | cv::CALIB_USE_EXTRINSIC_GUESS);
    } else {
      // The fisheye camera observes fewer points, so exchanging the two sets is observable.
      Views partial, second;
      for (size_t i = 0; i < s.objects.size(); ++i) {
        partial.push_back(s.objects[i].colRange(1, 18));
        second.push_back(s.wideRight[i].colRange(1, 18));
      }
      if (name == "register") {
        rms = cv::registerCameras(s.objects, partial, s.left, second, k1, d1, cv::CALIB_MODEL_PINHOLE, k2, s.f2,
                                  cv::CALIB_MODEL_FISHEYE, r, t, e, fundamental, errors);
      } else {
        rms = cv::registerCameras(s.objects, partial, s.left, second, k1, d1, cv::CALIB_MODEL_PINHOLE, k2, s.f2,
                                  cv::CALIB_MODEL_FISHEYE, r, t, e, fundamental, rotations, translations, errors);
      }
    }
    out.values(name + "RMS", {rms});
    out.write(name + "R", r);
    out.write(name + "T", t);
    out.write(name + "E", e);
    out.write(name + "F", fundamental);
    if (name != "stereo") out.write(name + "Errors", errors);
    if (!rotations.empty()) {
      out.views(name + "Rvecs", rotations);
      out.views(name + "Tvecs", translations);
    }
    if (name.find("stereo") == 0) {
      out.views(name + "Ks", {k1, k2});
      out.views(name + "Ds", {d1, d2});
    }
  }
}

static void wideAngle(const CameraFixtures &out, const Rig &s) {
  cv::Mat k = s.k1.clone(), d = s.f1.clone();
  Views rotations, translations;
  const int flags = cv::fisheye::CALIB_USE_INTRINSIC_GUESS | cv::fisheye::CALIB_FIX_SKEW |
                    cv::fisheye::CALIB_RECOMPUTE_EXTRINSIC | cv::fisheye::CALIB_FIX_K3 | cv::fisheye::CALIB_FIX_K4;
  const double rms = cv::fisheye::calibrate(s.objects, s.wideLeft, s.size, k, d, rotations, translations, flags,
                                             {cv::TermCriteria::COUNT, 8, 0});
  out.values("fishRMS", {rms});
  out.write("fishK", k);
  out.write("fishD", d);
  out.views("fishR", rotations);
  out.views("fishT", translations);
  for (bool detailed : {false, true}) {
    const std::string name = detailed ? "wideExtended" : "wide";
    cv::Mat k1 = s.k1.clone(), k2 = s.k2.clone(), d1 = s.f1.clone(), d2 = s.f2.clone(), r, t;
    double error;
    if (detailed) {
      rotations.clear();
      translations.clear();
      error = cv::fisheye::stereoCalibrate(s.objects, s.wideLeft, s.wideRight, k1, d1, k2, d2, s.size,
                                            r, t, rotations, translations, cv::fisheye::CALIB_FIX_INTRINSIC,
                                            {cv::TermCriteria::COUNT, 6, 0});
      out.views(name + "Rvecs", rotations);
      out.views(name + "Tvecs", translations);
    } else {
      error = cv::fisheye::stereoCalibrate(s.objects, s.wideLeft, s.wideRight, k1, d1, k2, d2, s.size, r, t);
    }
    out.values(name + "RMS", {error});
    out.write(name + "R", r);
    out.write(name + "T", t);
    out.views(name + "Ks", {k1, k2});
    out.views(name + "Ds", {d1, d2});
  }
}

static void multiview(const CameraFixtures &out, const Rig &s) {
  cv::Mat visibility(2, int(s.objects.size()), CV_8U, cv::Scalar(1));
  visibility.at<uchar>(1, 4) = 0;
  const cv::Mat models(2, 1, CV_8U, cv::Scalar(cv::CALIB_MODEL_PINHOLE));
  const cv::Mat flags(2, 1, CV_32S, cv::Scalar(cv::CALIB_FIX_K3 | cv::CALIB_ZERO_TANGENT_DIST));
  const std::vector<Views> observations{s.left, s.right};
  const std::vector<cv::Size> sizes{s.size, s.size};
  out.write("visibility", visibility);
  out.write("models", models);
  for (bool detailed : {false, true}) {
    const std::string name = detailed ? "multiExtended" : "multi";
    Views cameras{s.k1.clone(), s.k2.clone()}, distortions{s.d1.clone(), s.d2.clone()}, poses, translations;
    double rms;
    if (detailed) {
      cv::Mat pairs, errors;
      Views r0, t0;
      rms = cv::calibrateMultiview(s.objects, observations, sizes, visibility, models, cameras, distortions, poses,
                                   translations, pairs, r0, t0, errors, flags, cv::CALIB_USE_INTRINSIC_GUESS,
                                   {cv::TermCriteria::COUNT, 7, 0});
      out.write("pairs", pairs);
      out.views("referenceR", r0);
      out.views("referenceT", t0);
      out.write("perFrame", errors);
    } else {
      rms = cv::calibrateMultiview(s.objects, observations, sizes, visibility, models, cameras, distortions, poses,
                                   translations, cv::noArray(), cv::CALIB_USE_INTRINSIC_GUESS);
    }
    out.values(name + "RMS", {rms});
    out.views(name + "Ks", cameras);
    out.views(name + "Ds", distortions);
    out.views(name + "Rs", poses);
    out.views(name + "Ts", translations);

    // Both overloads accept initial camera poses but pass zero flags to the
    // pairwise initializer in 5.1. The ordinary fixtures also cover this case.
    Views rotations, shifts;
    for (size_t i = 0; i < sizes.size(); ++i) {
      rotations.push_back(cv::Mat_<double>({3, 1}, {0.5, 0.6, 0.7}));
      shifts.push_back(cv::Mat_<double>({3, 1}, {-7, 6, 15}));
    }
    const int useBoth = cv::CALIB_USE_INTRINSIC_GUESS | cv::CALIB_USE_EXTRINSIC_GUESS;
    const double seeded = detailed
      ? cv::calibrateMultiview(s.objects, observations, sizes, visibility, models, cameras, distortions, rotations,
                               shifts, cv::noArray(), cv::noArray(), cv::noArray(), cv::noArray(), flags, useBoth,
                               {cv::TermCriteria::COUNT, 7, 0})
      : cv::calibrateMultiview(s.objects, observations, sizes, visibility, models, cameras, distortions, rotations,
                               shifts, cv::noArray(), useBoth);
    CV_Assert(seeded == rms);
    for (size_t i = 0; i < sizes.size(); ++i) {
      CV_Assert(cv::norm(poses[i], rotations[i], cv::NORM_INF) == 0);
      CV_Assert(cv::norm(translations[i], shifts[i], cv::NORM_INF) == 0);
    }
  }
}

static void robot(const CameraFixtures &out) {
  // A fixed camera-to-gripper and target-to-base transform across five robot poses.
  cv::Mat x, y;
  cv::Rodrigues(cv::Vec3d(0.13, -0.07, 0.18), x);
  cv::Rodrigues(cv::Vec3d(0.04, 0.15, -0.22), y);
  const cv::Mat tx = cv::Mat_<double>({3, 1}, {0.1, 0.07, -0.09});
  const cv::Mat ty = cv::Mat_<double>({3, 1}, {1.8, -0.6, 2.4});
  const cv::Vec3d poses[] = {{0.4, -0.1, 0.02}, {-0.3, 0.5, 0.25}, {0.12, 0.31, -0.43},
                              {-0.28, 0.06, 0.5}, {-0.02, -0.44, 0.29}};
  Views gripR, gripT, baseR, baseT, targetR, targetT;
  int i = 0;
  for (const auto &pose : poses) {
    cv::Mat r;
    cv::Rodrigues(pose, r);
    const cv::Mat t = cv::Mat_<double>({3, 1}, {0.1 * i, 0.2 * (i % 3), 0.05 * i * i});
    gripR.push_back(r);
    gripT.push_back(t);
    baseR.push_back(r.t());
    baseT.push_back(-r.t() * t);
    targetR.push_back(x.t() * r.t() * y);
    targetT.push_back(x.t() * (r.t() * (ty - t) - tx));
    ++i;
  }
  out.views("gripR", gripR);
  out.views("gripT", gripT);
  out.views("baseR", baseR);
  out.views("baseT", baseT);
  out.views("targetR", targetR);
  out.views("targetT", targetT);
  cv::Mat r, t, otherR, otherT;
  cv::calibrateHandEye(gripR, gripT, targetR, targetT, r, t, cv::CALIB_HAND_EYE_PARK);
  out.write("cameraToGripR", r);
  out.write("cameraToGripT", t);
  cv::calibrateRobotWorldHandEye(targetR, targetT, baseR, baseT, r, t, otherR, otherT);
  out.write("baseToWorldR", r);
  out.write("baseToWorldT", t);
  out.write("gripToCameraR", otherR);
  out.write("gripToCameraT", otherT);
  out.values("modelsAndMethods", {double(cv::CALIB_MODEL_FISHEYE), double(cv::CALIB_HAND_EYE_PARK),
                                   double(cv::CALIB_ROBOT_WORLD_HAND_EYE_SHAH)});
}

void calibration(Fixtures &f) {
  const CameraFixtures out{f, "calib/"};
  const Rig rig;
  out.write("board", rig.objects.front());
  out.write("k1", rig.k1);
  out.write("k2", rig.k2);
  out.write("d1", rig.d1);
  out.write("d2", rig.d2);
  out.write("f1", rig.f1);
  out.write("f2", rig.f2);
  out.views("left", rig.left);
  out.views("right", rig.right);
  out.views("wideLeft", rig.wideLeft);
  out.views("wideRight", rig.wideRight);
  intrinsics(out, rig);
  pairCalibration(out, rig);
  wideAngle(out, rig);
  robot(out);
  multiview(out, rig);
}

}  // namespace generated
