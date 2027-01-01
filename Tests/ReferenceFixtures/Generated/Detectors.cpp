#include "Bindings.hpp"

#include <opencv2/imgproc.hpp>

namespace generated {
namespace {

void houghTemplate(Fixtures &f) {
  using namespace cv;
  Mat patch(19, 23, CV_8U, Scalar()), image(51, 79, CV_8U, Scalar());
  rectangle(patch, Rect(3, 3, 6, 13), Scalar(235), FILLED);
  rectangle(patch, Rect(7, 11, 12, 5), Scalar(235), FILLED);
  circle(patch, {15, 5}, 2, Scalar(157), FILLED);
  patch.copyTo(image(Rect(8, 6, 23, 19)));
  patch.copyTo(image(Rect(44, 26, 23, 19)));
  // Occlude the dot on the second copy. Equal votes otherwise leave the order to std::sort.
  circle(image, {59, 31}, 2, Scalar(), FILLED);
  f.write("imgproc/template", patch);
  f.write("imgproc/templateScene", image);

  auto detector = createGeneralizedHoughBallard();
  detector->setCannyLowThresh(27);
  detector->setCannyHighThresh(91);
  detector->setMinDist(6.5);
  detector->setDp(1.5);
  detector->setMaxBufferSize(123);
  detector->setLevels(64);
  detector->setVotesThreshold(21);
  numbers(f, "detectors/ballard", {double(detector->getCannyLowThresh()), double(detector->getCannyHighThresh()),
                                   detector->getMinDist(), detector->getDp(), double(detector->getMaxBufferSize()),
                                   double(detector->getLevels()), double(detector->getVotesThreshold())});
  Mat positions, votes;
  detector->setTemplate(patch, {10, 8});
  detector->detect(image, positions, votes);
  CV_Assert(positions.total() >= 2 && votes.total() == positions.total());
  f.write("imgproc/positions", positions);
  f.write("imgproc/votes", votes);

  Mat edges, dx, dy;
  Canny(patch, edges, 27, 91);
  Sobel(patch, dx, CV_32F, 1, 0);
  Sobel(patch, dy, CV_32F, 0, 1);
  detector->setTemplate(edges, dx, dy, {7, 6});
  Canny(image, edges, 27, 91);
  Sobel(image, dx, CV_32F, 1, 0);
  Sobel(image, dy, CV_32F, 0, 1);
  detector->detect(edges, dx, dy, positions, votes);
  f.write("imgproc/edgePositions", positions);
  f.write("imgproc/edgeVotes", votes);

  auto guil = createGeneralizedHoughGuil();
  guil->setMaxBufferSize(211);
  guil->setMinDist(5.5);
  guil->setLevels(36);
  guil->setXi(90);
  guil->setAngleEpsilon(1.5);
  guil->setMinAngle(0);
  guil->setMaxAngle(34);
  guil->setAngleStep(3.5);
  guil->setAngleThresh(9);
  guil->setMinScale(0.75);
  guil->setMaxScale(1.25);
  guil->setScaleStep(0.125);
  guil->setScaleThresh(13);
  guil->setPosThresh(25);
  numbers(f, "detectors/guil", {double(guil->getMaxBufferSize()), guil->getMinDist(), double(guil->getLevels()),
                                guil->getXi(), guil->getAngleEpsilon(), guil->getMinAngle(), guil->getMaxAngle(),
                                guil->getAngleStep(), double(guil->getAngleThresh()), guil->getMinScale(),
                                guil->getMaxScale(), guil->getScaleStep(), double(guil->getScaleThresh()),
                                double(guil->getPosThresh())});
  guil->setTemplate(patch);
  guil->detect(image, positions, votes);
  CV_Assert(positions.total() >= 2 && votes.total() == positions.total());
  CV_Assert(votes.at<Vec3i>(0, 0)[0] != votes.at<Vec3i>(0, 1)[0]);
  f.write("imgproc/guilPositions", positions);
  f.write("imgproc/guilVotes", votes);
}

void linesAndCircles(Fixtures &f) {
  using namespace cv;
  Mat image(52, 73, CV_8U, Scalar());
  line(image, {6, 15}, {63, 15}, Scalar(255));
  line(image, {31, 24}, {31, 48}, Scalar(255));
  f.write("imgproc/straight", image);
  std::vector<Vec4i> segments;
  HoughLinesP(image, segments, 1, CV_PI / 180, 17, 15, 2);
  CV_Assert(!segments.empty());
  f.write("imgproc/segments", Mat(segments, true));
  std::vector<Vec2f> lines;
  std::vector<Vec3f> scored;
  HoughLines(image, lines, 1, CV_PI / 180, 23);
  HoughLines(image, scored, 1, CV_PI / 180, 23);
  f.write("imgproc/lines", Mat(lines, true));
  f.write("imgproc/scoredLines", Mat(scored, true));

  Mat ring(65, 81, CV_8U, Scalar());
  circle(ring, {39, 27}, 16, Scalar(255), 2);
  f.write("imgproc/ring", ring);
  std::vector<Vec3f> circles;
  std::vector<Vec4f> withScores;
  HoughCircles(ring, circles, HOUGH_GRADIENT, 1, 25, 95, 12, 10, 20);
  HoughCircles(ring, withScores, HOUGH_GRADIENT, 1, 25, 95, 12, 10, 20);
  CV_Assert(!circles.empty() && !withScores.empty());
  f.write("imgproc/circles", Mat(circles, true));
  f.write("imgproc/scoredCircles", Mat(withScores, true));

  auto detector = createLineSegmentDetector(LSD_REFINE_ADV, 1, 0.6, 2, 22.5, 0, 0.7, 512);
  std::vector<Vec4f> endpoints;
  std::vector<double> width, precision, nfa;
  detector->detect(image, endpoints, width, precision, nfa);
  CV_Assert(!endpoints.empty() && width.size() == endpoints.size() && precision.size() == width.size() && nfa.size() == width.size());
  f.write("imgproc/endpoints", Mat(endpoints, true));
  numbers(f, "detectors/width", width);
  numbers(f, "detectors/precision", precision);
  numbers(f, "detectors/significance", nfa);
}

}  // namespace

void detectors(Fixtures &f) {
  houghTemplate(f);
  linesAndCircles(f);
}

}  // namespace generated
