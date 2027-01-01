#include "Bindings.hpp"

#include <opencv2/imgproc.hpp>

namespace generated {

void drawings(Fixtures &f) {
  using namespace cv;
  Mat canvas(39, 67, CV_8UC3, Scalar(3, 5, 11));
  f.write("imgproc/canvas", canvas);
  rectangle(canvas, {3, 2}, {18, 12}, Scalar(200, 30, 70), 2, LINE_4);
  rectangle(canvas, Rect(29, 6, 12, 8), Scalar(21, 97, 131), FILLED);
  f.write("imgproc/rectangles", canvas);
  arrowedLine(canvas, {12, 69}, {70, 47}, Scalar(17, 83, 223), 1, LINE_8, 1, 0.21);
  circle(canvas, {52, 23}, 9, Scalar(40, 211, 13), 2, LINE_4);
  ellipse(canvas, {25, 19}, {13, 7}, 23, 45, 217, Scalar(123, 51, 196), 2);
  f.write("imgproc/curves", canvas);
  std::vector<Point> arc;
  ellipse2Poly({51, 12}, {9, 6}, 18, 10, 290, 27, arc);
  f.write("imgproc/arc", Mat(arc, true));
  polylines(canvas, std::vector<std::vector<Point>>{arc, {{6, 17}, {15, 26}, {21, 23}}},
            false, Scalar(150, 88, 55), 1, LINE_8);
  f.write("imgproc/paths", canvas);

  const Mat camera = Mat_<double>({3, 3}, {59, 0, 27, 0, 47, 21, 0, 0, 1});
  const Mat rotation = Mat_<double>({3, 1}, {0.13, -0.23, 0.07});
  const Mat translation = Mat_<double>({3, 1}, {0.35, -0.45, 3.8});
  drawFrameAxes(canvas, camera, noArray(), rotation, translation, 0.95f, 2);
  f.write("imgproc/axes", canvas);

  Mat letters(42, 84, CV_8U, Scalar(13));
  const double scale = getFontScaleFromHeight(FONT_HERSHEY_DUPLEX, 13, 2);
  putText(letters, "Ab7", {3, 16}, FONT_HERSHEY_DUPLEX, scale, Scalar(207), 2, LINE_8);
  f.write("imgproc/legacyText", letters);
  FontFace face("sans");
  const auto name = face.getName();
  const bool selected = face.set("sans");
  const bool registered = FontFace::setBuiltinFont("missing-slot", "");
  std::vector<int> original, instance;
  face.getInstance(original);
  const bool assigned = face.setInstance({0x74686777, 475 << 16});  // wght
  const bool observed = face.getInstance(instance);
  const auto next = putText(letters, "Open 5", {4, 33}, Scalar(249), face, 14, 625, PUT_TEXT_ALIGN_LEFT, Range(3, 80));
  const auto box = getTextSize(letters.size(), "Open 5", {4, 33}, face, 14, 625, PUT_TEXT_ALIGN_LEFT, Range(3, 80));
  face.setInstance(original);
  f.write("imgproc/text", letters);
  text(f, "drawing/font", name);
  std::vector<double> results{scale, double(selected), double(registered), double(assigned), double(observed),
                              double(next.x), double(next.y), double(box.x), double(box.y),
                              double(box.width), double(box.height)};
  results.insert(results.end(), instance.begin(), instance.end());
  numbers(f, "drawing/measurements", results);
}

}  // namespace generated
