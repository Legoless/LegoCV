#include "Dnn.hpp"
#include "DnnNetworks.hpp"

namespace generated {
namespace {

using namespace cv;
using namespace cv::dnn;

// Exercise the four output forms, including the two without a score vector.
void regions(Fixtures &f, const String &name, TextDetectionModel &model, const Mat &frame) {
  std::vector<std::vector<Point>> polygons, unscored;
  std::vector<RotatedRect> boxes, rectangles;
  std::vector<float> scores, confidences;
  model.detect(frame, polygons, scores);
  model.detect(frame, unscored);
  model.detectTextRectangles(frame, boxes, confidences);
  model.detectTextRectangles(frame, rectangles);
  CV_Assert(!polygons.empty() && polygons == unscored && scores == confidences);
  CV_Assert(boxes.size() == rectangles.size() && boxes.size() == scores.size());
  std::vector<double> points, rotated;
  for (const auto &polygon : polygons) {
    points.push_back(double(polygon.size()));
    for (Point p : polygon) points.insert(points.end(), {double(p.x), double(p.y)});
  }
  for (size_t i = 0; i < boxes.size(); ++i) {
    const auto &r = boxes.at(i), &other = rectangles.at(i);
    CV_Assert(r.center == other.center && r.size == other.size && r.angle == other.angle);
    rotated.insert(rotated.end(), {r.center.x, r.center.y, r.size.width, r.size.height, r.angle});
  }
  numbers(f, "dnn/" + name + "Points", points);
  numbers(f, "dnn/" + name + "Rotated", rotated);
  f.write("dnn/" + name + "Scores", Mat(scores, true));
}

void detectors(Fixtures &f, const MediaDirectory &directory) {
  const auto east = network::east();
  TextDetectionModel_EAST first(dnnFile(f, directory, "east.onnx", east));
  TextDetectionModel_EAST second(readNetFromONNX(east));
  second.setConfidenceThreshold(0.75f).setNMSThreshold(0.375f);
  numbers(f, "dnn/east", {first.getConfidenceThreshold(), first.getNMSThreshold(),
                           second.getConfidenceThreshold(), second.getNMSThreshold()});
  Mat peaks = Mat::zeros(3, 5, CV_32F);
  peaks.at<float>(1, 1) = 0.875f;
  peaks.at<float>(2, 4) = 0.6875f;
  f.write("dnn/peaks", peaks);
  regions(f, "east", first, peaks);
  regions(f, "strict", second, peaks);

  const auto db = network::reshapeImage(16, 24, {16, 24});
  TextDetectionModel_DB plain(dnnFile(f, directory, "db.onnx", db));
  TextDetectionModel_DB tuned(readNetFromONNX(db));
  tuned.setBinaryThreshold(0.375f).setPolygonThreshold(0.625f).setUnclipRatio(1.25).setMaxCandidates(3);
  numbers(f, "dnn/db", {plain.getBinaryThreshold(), plain.getPolygonThreshold(), plain.getUnclipRatio(),
                         double(plain.getMaxCandidates()), tuned.getBinaryThreshold(), tuned.getPolygonThreshold(),
                         tuned.getUnclipRatio(), double(tuned.getMaxCandidates())});
  Mat block = Mat::zeros(16, 24, CV_32F);
  block(Rect(3, 4, 12, 6)).setTo(0.875f);
  f.write("dnn/block", block);
  regions(f, "db", plain, block);
  regions(f, "tuned", tuned, block);
}

void recognize(Fixtures &f, const MediaDirectory &directory) {
  const auto bytes = network::reshapeImage(6, 3, {6, 1, 3});
  TextRecognitionModel greedy(dnnFile(f, directory, "ctc.onnx", bytes)), beam(readNetFromONNX(bytes));
  greedy.setVocabulary({"a", "β"}).setDecodeType("CTC-greedy");
  beam.setDecodeType("CTC-prefix-beam-search").setVocabulary(greedy.getVocabulary())
      .setDecodeOptsCTCPrefixBeamSearch(4, 2);
  Mat letters = Mat::zeros(6, 6, CV_32F);
  // Two sequences, one time step per row. Token zero is the blank that
  // separates two occurrences of the same symbol in the first sequence.
  const int left[] = {1, 1, 0, 1, 2, 2}, right[] = {2, 2, 0, 1, 1, 0};
  for (int i = 0; i < 6; ++i) {
    letters.at<float>(i, left[i]) = 9;
    letters.at<float>(i, right[i] + 3) = 9;
  }
  f.write("dnn/letters", letters);
  const std::vector<Rect> rois{{3, 0, 3, 6}, {0, 0, 3, 6}};
  std::vector<String> words;
  greedy.recognize(letters, rois, words);
  const auto vocabulary = beam.getVocabulary();
  text(f, "dnn/recognition", greedy.getDecodeType() + "/" + beam.getDecodeType() + "/" +
       vocabulary.at(0) + "/" + vocabulary.at(1) + "/" + words.at(0) + "/" + words.at(1) + "/" +
       greedy.recognize(letters(rois[0])) + "/" + beam.recognize(letters(rois[1])));
}

void tokenizer(Fixtures &f, const MediaDirectory &directory) {
  const String config = R"({"method":"WordPiece"})";
  const String json = R"({"model":{"type":"WordPiece","vocab":{"[UNK]":0,"[CLS]":1,"[SEP]":2,)"
                      R"("sun":3,"##ny":4,"sky":5,"!":6,"cloud":7,"##s":8}}})";
  dnnFile(f, directory, "config.json", {config.begin(), config.end()});
  dnnFile(f, directory, "tokenizer.json", {json.begin(), json.end()});
  auto tokenizer = Tokenizer::load(directory.file(""));
  const auto single = tokenizer.encode("Sunny sky!");
  const auto pair = tokenizer.encode(std::vector<String>{"Clouds", "Sunny sky!"});
  f.write("dnn/single", Mat(single, true));
  f.write("dnn/pair", Mat(pair, true));
  text(f, "dnn/decoded", tokenizer.decode(pair));
}

}  // namespace

void dnnText(Fixtures &f) {
  const MediaDirectory directory;
  detectors(f, directory);
  recognize(f, directory);
  tokenizer(f, directory);
}

}  // namespace generated
