#include "Bindings.hpp"

#include <opencv2/calib.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/flann.hpp>
#include <opencv2/geometry.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/photo.hpp>
#include <opencv2/photo/ccm.hpp>
#include <opencv2/ptcloud.hpp>
#include <opencv2/stereo.hpp>
#include <opencv2/stitching/detail/util.hpp>
#include <opencv2/videoio.hpp>

namespace generated {

// Small, model-free cases for the all-module build.
void modules(Fixtures &f) {
  cv::flann::Index index;
  index.release();

  const cv::Mat input = f.scene(cv::Rect(5, 3, 8, 8)).clone();
  f.write("Generated/patch", input);
  std::vector<uchar> png;
  if (!cv::imencode(".png", input, png)) CV_Error(cv::Error::StsError, "PNG encoder");
  f.write("Generated/decoded", cv::imdecode(png, cv::IMREAD_COLOR));

  const int calibration = cv::CALIB_USE_INTRINSIC_GUESS | cv::CALIB_FIX_FOCAL_LENGTH;
  const int fisheye = cv::fisheye::CALIB_RECOMPUTE_EXTRINSIC | cv::fisheye::CALIB_FIX_K4;
  auto stereo = cv::StereoSGBM::create();
  stereo->setMode(cv::StereoSGBM::MODE_HH);
  numbers(f, "anonymous", {double(calibration), double(fisheye), double(stereo->getMode())});
  cv::Mat mask(8, 8, CV_8U, cv::Scalar()), repaired;
  mask.at<uchar>(3, 4) = 255;
  cv::inpaint(input, mask, repaired, 2, cv::INPAINT_TELEA);
  f.write("Generated/repaired", repaired);

  cv::Mat gamma;
  cv::ccm::gammaCorrection(input, gamma, 2.0);
  f.write("Generated/gamma", gamma);
  cv::Mat blob = cv::dnn::blobFromImage(input, 0.5, {}, cv::Scalar(1, 2, 3), true);
  f.write("Generated/blob", blob);
  std::vector<cv::Mat> images;
  cv::dnn::imagesFromBlob(blob, images);
  f.write("Generated/plane", images.at(0));

  cv::Mat marker;
  auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
  cv::aruco::generateImageMarker(dictionary, 7, 24, marker);
  f.write("Generated/marker", marker);
  const cv::Moments m = cv::moments(marker, true);
  cv::Mat hu;
  cv::HuMoments(m, hu);
  f.write("Generated/hu", hu);

  cv::Mat cloud = cv::Mat_<float>({4, 3}, {1, 4, -2, 3, 7, -5, 4, 2, 9, -1, 6, 8});
  cv::Mat low, high;
  cv::boundingBox3D(cloud, low, high);
  f.write("Generated/lower", low);
  f.write("Generated/upper", high);

  const cv::Rect valid = cv::getValidDisparityROI({1, 2, 120, 80}, {3, 4, 90, 75}, 0, 16, 5);
  const auto bounds = cv::detail::resultRoi({{1, 2}, {5, 6}}, std::vector<cv::Size>{{8, 9}, {4, 7}});
  const int code = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
  numbers(f, "modules", {double(valid.x), double(valid.y), double(valid.width), double(valid.height),
                          double(bounds.x), double(bounds.y), double(bounds.width), double(bounds.height),
                          double(code), m.m00, m.m10, m.m01});

  // Two tilted views of a planar grid. Record the input points as well as the estimate.
  std::vector<cv::Point3f> object;
  std::vector<cv::Point2f> first, second;
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 4; ++x) {
      object.emplace_back(float(x), float(y), 0.f);
      first.emplace_back(50.f + 80.f * x / (5.f + 0.6f * y), 40.f + 64.f * y / (5.f + 0.6f * y));
      second.emplace_back(50.f + 64.f * x / (5.f + 0.6f * x), 40.f + 80.f * y / (5.f + 0.6f * x));
    }
  }
  cv::Mat grid(object, true), a(first, true), b(second, true);
  f.write("Generated/grid", grid);
  f.write("Generated/view1", a);
  f.write("Generated/view2", b);
  f.write("Generated/camera", cv::initCameraMatrix2D(std::vector<cv::Mat>{grid, grid},
                                                    std::vector<cv::Mat>{a, b}, {101, 81}));
}

}  // namespace generated
