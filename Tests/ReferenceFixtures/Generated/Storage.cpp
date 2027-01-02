#include "Media.hpp"

#include <opencv2/features.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

namespace generated {
namespace {

void writeDocument(cv::FileStorage &file, const cv::Mat &patch) {
  file.writeComment("a small image");
  file.startWriteStruct("pair", cv::FileNode::MAP);
  file.write("id", -37);
  file.write("active", true);
  file.write("samples", int64_t(5100000007));
  file.write("scale", 0.15625);
  file.write("name", std::string("red & blue"));
  file.write("names", std::vector<std::string>{"north", "south", "east"});
  file.write("patch", patch);
  file.startWriteStruct("steps", cv::FileNode::SEQ | cv::FileNode::FLOW);
  file.write("", 7);
  file.write("", -3);
  file.endWriteStruct();
  file.endWriteStruct();
  file.write("tail", 17);
}

std::string bytes(const std::string &path) {
  std::ifstream input(path, std::ios::binary);
  CV_Assert(input.is_open());
  return std::string(std::istreambuf_iterator<char>(input), {});
}

}  // namespace

void storage(Fixtures &f) {
  using namespace cv;
  MediaDirectory directory;
  const Mat patch = f.scene(Rect(11, 3, 5, 2));
  for (const std::string ext : {"yml", "json", "xml"}) {
    const std::string key = "storage/" + ext;
    const auto path = directory.file("sample." + ext);
    FileStorage disk(path, FileStorage::WRITE), memory;
    const bool opened = memory.open("sample." + ext, FileStorage::WRITE | FileStorage::MEMORY);
    writeDocument(disk, patch);
    writeDocument(memory, patch);
    disk.release();
    const auto encoded = memory.releaseAndGetString();
    CV_Assert(bytes(path) == encoded);
    text(f, key, encoded);

    FileStorage reader(path, FileStorage::READ);
    FileNode root = reader.root(), pair = reader.getFirstTopLevelNode(), missing = reader["absent"];
    const auto names = pair["names"], steps = pair["steps"], flag = pair["active"];
    std::string keys;
    for (const auto &name : pair.keys()) keys += name + ",";
    text(f, key + "Names", pair.name() + "|" + keys + "|" + pair["name"].string() + "|" + names[1].string());
    numbers(f, key + "Nodes", {
        double(opened), double(memory.isOpened()), double(reader.isOpened()), double(reader.getFormat()),
        double(root.type()), double(root.size()), double(pair.isMap()), double(pair.isNamed()), double(pair.rawSize()),
        double(pair["id"].isInt()), pair["id"].real(), double(flag.type()), double(flag.isString() ? flag.string() == "true" : flag.real() == 1),
        pair["samples"].real(), double(pair["scale"].isReal()), pair["scale"].real(), double(pair["name"].isString()),
        double(names.isSeq()), double(names.size()), double(names[1].isNamed()), steps[0].real(), steps[1].real(),
        root["tail"].real(), double(missing.empty()), double(missing.isNone()), double(FileNode().empty())});
    f.write("core/" + ext + "Patch", pair["patch"].mat());
  }

  const auto streams = directory.file("streams.yml");
  FileStorage first(streams, FileStorage::WRITE);
  first.write("level", -59);
  first.release();
  FileStorage second(streams, FileStorage::APPEND);
  second.write("scale", 0.1875);
  second.release();
  FileStorage both(streams, FileStorage::READ);
  numbers(f, "storage/streams", {both.root(0)["level"].real(), both.root(1)["scale"].real(),
                                  double(both.root(0)["scale"].empty()), double(both["absent"].empty()),
                                  double(both["absent"].name().size()), double(FileNode().name().size())});

  FileStorage settings("settings.yml", FileStorage::WRITE | FileStorage::MEMORY);
  const std::vector<Ptr<Algorithm>> algorithms{
      ORB::create(91), SIFT::create(37), BFMatcher::create(), makePtr<aruco::ArucoDetector>()};
  for (size_t i = 0; i < algorithms.size(); ++i)
    algorithms[i]->write(settings, "algorithm" + std::to_string(i));
  CV_Assert(aruco::DetectorParameters().writeDetectorParameters(settings, "detector"));
  CV_Assert(aruco::RefineParameters().writeRefineParameters(settings, "refine"));
  aruco::getPredefinedDictionary(aruco::DICT_4X4_50).writeDictionary(settings, "dictionary");
  text(f, "storage/writers", settings.releaseAndGetString());

  Ptr<Algorithm> model = ORB::create(91, 1.25f, 4);
  FileStorage file("algorithm.yml", FileStorage::WRITE | FileStorage::MEMORY);
  model->write(file);
  const auto yaml = file.releaseAndGetString();
  text(f, "storage/algorithm", yaml);
  const auto path = directory.file("model.json");
  // The JSON writer rejects the dot in ORB's default key, "Feature2D.ORB".
  int failure = 0;
  try {
    model->save(path);
  } catch (const Exception &error) {
    failure = error.code;
  }
  CV_Assert(failure == Error::StsBadArg);
  createCLAHE()->save(path);
  text(f, "storage/saved", bytes(path));
  FileStorage reader(yaml, FileStorage::READ | FileStorage::MEMORY);
  auto restored = ORB::create();
  Ptr<Algorithm> algorithm = restored;
  algorithm->read(reader.root());
  numbers(f, "storage/restored", {double(failure), double(algorithm->empty()), double(restored->getMaxFeatures()),
                                   restored->getScaleFactor(), double(restored->getNLevels())});
}

}  // namespace generated
