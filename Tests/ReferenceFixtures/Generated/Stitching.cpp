#include "Media.hpp"

#include <opencv2/stitching/detail/blenders.hpp>
#include <opencv2/stitching/detail/timelapsers.hpp>

namespace generated {

void stitching(Fixtures &f) {
  using namespace cv::detail;
  cv::Mat image;
  f.scene(cv::Rect(5, 3, 9, 7)).convertTo(image, CV_16S);
  f.write("stitching/input", image);
  std::vector<cv::UMat> pyramid;
  // The signed-input path subtracts the expanded level from the input itself.
  createLaplacePyr(image.clone(), 2, pyramid);
  for (size_t i = 0; i < pyramid.size(); ++i)
    f.write("stitching/level" + std::to_string(i), pyramid[i].getMat(cv::ACCESS_READ));
  restoreImageFromLaplacePyr(pyramid);
  for (size_t i = 0; i < pyramid.size(); ++i)
    f.write("stitching/restored" + std::to_string(i), pyramid[i].getMat(cv::ACCESS_READ));

  const std::vector<cv::Point> corners{{-3, 2}, {1, 4}};
  const cv::Mat mask(image.size(), CV_8U, cv::Scalar(255));
  for (int kind : {Timelapser::AS_IS, Timelapser::CROP}) {
    auto timer = Timelapser::createDefault(kind);
    timer->initialize(corners, {image.size(), image.size()});
    const std::string name = kind == Timelapser::AS_IS ? "stitching/full" : "stitching/crop";
    for (size_t i = 0; i < corners.size(); ++i) {
      if (i == 0) timer->process(image, mask, corners[i]);
      else timer->process(image, cv::noArray(), corners[i]);
      f.write(name + std::to_string(i), timer->getDst().getMat(cv::ACCESS_READ));
    }
  }
}

}  // namespace generated
