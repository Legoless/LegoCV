#include "Checks.hpp"

#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

namespace generated {

void coordinates(Fixtures &f, const std::string &name, const std::vector<cv::Mat> &corners) {
  std::vector<double> values{double(corners.size())};
  for (const auto &row : corners) {
    CV_Assert(row.type() == CV_32FC2 && row.total() == 4);
    values.insert(values.end(), row.ptr<float>(), row.ptr<float>() + 8);
  }
  numbers(f, "boards/" + name, values);
}

namespace {

using namespace cv::aruco;

void pose(Fixtures &f, const std::string &name, const cv::Mat &object, const cv::Mat &image) {
  const cv::Mat camera = cv::Mat_<double>({3, 3}, {387, 0, 123, 0, 394, 93, 0, 0, 1});
  cv::Mat r, t;
  CV_Assert(cv::solvePnP(object, image, camera, cv::noArray(), r, t));
  f.write("boards/" + name + "Object", object);
  f.write("boards/" + name + "Image", image);
  f.write("boards/" + name + "Rotation", r);
  f.write("boards/" + name + "Translation", t);
}

void grid(Fixtures &f, const Dictionary &dict) {
  const std::vector<int> layout{9, 3, 17, 26, 2, 7};
  GridBoard board({3, 2}, 4, 1, dict, layout);
  const auto size = board.getGridSize();
  const auto bound = board.getRightBottomCorner();
  std::vector<double> geometry{double(size.width), double(size.height), board.getMarkerLength(),
                               board.getMarkerSeparation(), bound.x, bound.y, bound.z};
  for (int id : board.getIds()) geometry.push_back(id);
  for (const auto &square : board.getObjPoints())
    for (auto point : square) geometry.insert(geometry.end(), {point.x, point.y, point.z});
  numbers(f, "boards/grid", geometry);
  f.write("boards/dictionary", board.getDictionary().bytesList);
  cv::Mat image;
  board.generateImage({248, 168}, image, 12);
  f.write("boards/grid", image);
  Board copy(board.getObjPoints(), board.getDictionary(), board.getIds());
  copy.generateImage({248, 168}, image, 12);
  f.write("boards/copy", image);

  ArucoDetector detector(dict);
  std::vector<cv::Mat> corners, rejected;
  cv::Mat ids, object, points, confidence;
  detector.detectMarkers(image, corners, ids, rejected);
  CV_Assert(ids.total() == layout.size());
  coordinates(f, "corners", corners);
  coordinates(f, "rejected", rejected);
  f.write("boards/ids", ids);
  copy.matchImagePoints(corners, ids, object, points);
  pose(f, "grid", object, points);
  cv::Mat marked;
  cv::cvtColor(image, marked, cv::COLOR_GRAY2BGR);
  drawDetectedMarkers(marked, corners, ids, {21, 183, 41});
  f.write("boards/marked", marked);

  detector.detectMarkersWithConfidence(image, corners, ids, confidence, rejected);
  f.write("boards/confidence", confidence);
  f.write("boards/confidentIds", ids);
  coordinates(f, "confidentCorners", corners);
  coordinates(f, "confidentRejected", rejected);
  // Hide a real marker among the rejected candidates. Refinement must append it.
  rejected = {corners.back()};
  corners.pop_back();
  ids = cv::Mat(std::vector<int>(ids.ptr<int>(), ids.ptr<int>() + ids.total() - 1), true);
  cv::Mat recovered;
  detector.refineDetectedMarkers(image, copy, corners, ids, rejected, cv::noArray(), cv::noArray(), recovered);
  CV_Assert(recovered.total() == 1 && rejected.empty() && ids.total() == layout.size());
  f.write("boards/recovered", recovered);
  f.write("boards/refinedIds", ids);
  coordinates(f, "refinedCorners", corners);
}

void charuco(Fixtures &f, const Dictionary &dict) {
  CharucoBoard board({5, 4}, 2, 1.25f, dict);
  const auto size = board.getChessboardSize();
  std::vector<double> geometry{double(size.width), double(size.height), board.getSquareLength(),
                               board.getMarkerLength(), double(board.getLegacyPattern())};
  cv::Mat image;
  board.setLegacyPattern(true);
  geometry.push_back(board.getLegacyPattern());
  board.generateImage({276, 226}, image, 13);
  f.write("boards/legacy", image);
  board.setLegacyPattern(false);
  board.generateImage({276, 226}, image, 13);
  f.write("boards/charuco", image);
  for (auto point : board.getChessboardCorners()) geometry.insert(geometry.end(), {point.x, point.y, point.z});
  for (auto groups : {board.getNearestMarkerIdx(), board.getNearestMarkerCorners()})
    for (const auto &row : groups) {
      geometry.push_back(double(row.size()));
      geometry.insert(geometry.end(), row.begin(), row.end());
    }
  geometry.push_back(board.checkCharucoCornersCollinear(std::vector<int>{0, 1, 3}));
  geometry.push_back(board.checkCharucoCornersCollinear(std::vector<int>{0, 2, 5}));
  numbers(f, "boards/charuco", geometry);

  CharucoDetector detector(board);
  cv::Mat corners, ids, markerIds, object, points;
  std::vector<cv::Mat> markers;
  detector.detectBoard(image, corners, ids, markers, markerIds);
  CV_Assert(ids.total() == 12 && markerIds.total() == 10);
  f.write("boards/chessCorners", corners);
  f.write("boards/chessIds", ids);
  f.write("boards/markerIds", markerIds);
  coordinates(f, "markers", markers);
  board.matchImagePoints(corners, ids, object, points);
  // OpenCV accepts the same vector as a row or column of two-channel points.
  for (int rows : {1, int(corners.total())}) {
    cv::Mat rowObject, rowImage;
    board.matchImagePoints(corners.reshape(2, rows), ids, rowObject, rowImage);
    CV_Assert(cv::norm(rowObject, object, cv::NORM_INF) == 0 && cv::norm(rowImage, points, cv::NORM_INF) == 0);
  }
  pose(f, "charuco", object, points);
  cv::Mat marked;
  cv::cvtColor(image, marked, cv::COLOR_GRAY2BGR);
  drawDetectedCornersCharuco(marked, corners, ids, {78, 42, 213});
  f.write("boards/chessMarks", marked);

  CharucoBoard diamond({3, 3}, 2, 1.25f, dict, std::vector<int>{8, 3, 42, 18});
  detector.setBoard(diamond);
  detector.getBoard().generateImage({174, 174}, image, 12);
  f.write("boards/diamond", image);
  std::vector<cv::Mat> diamonds;
  cv::Mat diamondIds;
  markers.clear();
  markerIds.release();
  detector.detectDiamonds(image, diamonds, diamondIds, markers, markerIds);
  CV_Assert(diamonds.size() == 1 && diamondIds.total() == 1);
  f.write("boards/diamondIds", diamondIds);
  f.write("boards/diamondMarkers", markerIds);
  coordinates(f, "diamonds", diamonds);
  coordinates(f, "diamondCorners", markers);
  cv::cvtColor(image, marked, cv::COLOR_GRAY2BGR);
  drawDetectedDiamonds(marked, diamonds, diamondIds, {210, 57, 14});
  f.write("boards/diamondMarks", marked);
}

}  // namespace

void boards(Fixtures &f) {
  const auto dictionary = getPredefinedDictionary(DICT_5X5_50);
  grid(f, dictionary);
  charuco(f, dictionary);
}

}  // namespace generated
