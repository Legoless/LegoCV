#include "Media.hpp"

#include <algorithm>
#include <opencv2/videoio.hpp>
#include <opencv2/videoio/registry.hpp>

namespace generated {
namespace {

using namespace cv;
using namespace cv::videoio_registry;

template <class F> double failure(F call) {
  try {
    call();
  } catch (const cv::Exception &e) {
    return e.code;
  }
  CV_Error(Error::StsError, "Expected a backend error");
}

void registry(Fixtures &f) {
  // Desktop registries include unloaded plugins. Record the portable file backends
  // separately from the native capture backend (AVFoundation or Video4Linux).
  std::vector<double> entries;
  for (const auto &list : {getBackends(), getCameraBackends(), getStreamBackends(),
                           getStreamBufferedBackends(), getWriterBackends()}) {
    for (auto api : list) {
      if (api == CAP_AVFOUNDATION || api == CAP_V4L2) continue;
      if (hasBackend(api)) {
        entries.push_back(api);
        entries.push_back(isBackendBuiltIn(api));
      }
    }
    entries.push_back(-1);
  }
  numbers(f, "videoio/backends", entries);
  int abi = 0, api = 0;
  numbers(f, "videoio/plugins", {
      failure([&] { getCameraBackendPluginVersion(CAP_IMAGES, abi, api); }),
      failure([&] { getStreamBackendPluginVersion(CAP_OPENCV_MJPEG, abi, api); }),
      failure([&] { getStreamBufferedBackendPluginVersion(CAP_IMAGES, abi, api); }),
      failure([&] { getWriterBackendPluginVersion(CAP_IMAGES, abi, api); })});
  const VideoDeviceInfo info;
  // Only a file backend is selected. Never enumerate the host's devices.
  numbers(f, "videoio/device", {double(info.cam_idx), double(info.cam_name.size()), double(info.backend),
                               double(enumerateDevices(CAP_IMAGES).size())});
  text(f, "videoio/names", getBackendName(CAP_IMAGES) + "," + getBackendName(CAP_OPENCV_MJPEG));
  numbers(f, "videoio/identifiers", {
      CAP_IMAGES, CAP_PROP_FRAME_WIDTH, VIDEOWRITER_PROP_QUALITY, VIDEOWRITER_PRESET_ULTRAFAST,
      VIDEO_ACCELERATION_NONE, CAP_PROP_DC1394_OFF, CAP_PROP_OPENNI_OUTPUT_MODE, CAP_OPENNI_IMAGE_GENERATOR_PRESENT,
      CAP_OPENNI_DEPTH_MAP, CAP_OPENNI_VGA_30HZ, CAP_PROP_GSTREAMER_QUEUE_LENGTH, CAP_PROP_PVAPI_MULTICASTIP,
      CAP_PVAPI_FSTRIGMODE_FREERUN, CAP_PVAPI_DECIMATION_OFF, CAP_PVAPI_PIXELFORMAT_MONO8, CAP_PROP_XI_DOWNSAMPLING,
      CAP_PROP_ARAVIS_AUTOTRIGGER, CAP_PROP_ANDROID_DEVICE_TORCH, CAP_PROP_IOS_DEVICE_FOCUS, CAP_PROP_GIGA_FRAME_OFFSET_X,
      CAP_PROP_INTELPERC_PROFILE_COUNT, CAP_INTELPERC_DEPTH_MAP, CAP_PROP_GPHOTO2_PREVIEW, CAP_PROP_IMAGES_BASE,
      CAP_OBSENSOR_DEPTH_MAP, CAP_PROP_OBSENSOR_INTRINSIC_FX});
  numbers(f, "videoio/propertyKeys", {
      CAP_PROP_BUFFERSIZE, CAP_PROP_HW_ACCELERATION_USE_OPENCL, VIDEOWRITER_PROP_HW_ACCELERATION_USE_OPENCL,
      VIDEOWRITER_PRESET_SUPERFAST, VIDEOWRITER_PRESET_VERYFAST, VIDEOWRITER_PRESET_VERYSLOW,
      CAP_OPENNI_SXGA_15HZ, CAP_OPENNI_SXGA_30HZ, CAP_OPENNI_QVGA_30HZ, CAP_OPENNI_QVGA_60HZ,
      CAP_PVAPI_DECIMATION_2OUTOF4, CAP_PVAPI_DECIMATION_2OUTOF8, CAP_PVAPI_DECIMATION_2OUTOF16,
      CAP_PROP_XI_GAMMAY, CAP_PROP_XI_GAMMAC, CAP_PROP_XI_FRAMERATE, CAP_INTELPERC_UVDEPTH_MAP,
      CAP_V4L2, CAP_FIREWARE, CAP_IEEE1394, CAP_DC1394, CAP_CMU1394, CAP_REALSENSE,
      CAP_PROP_OPENNI_REGISTRATION_ON, CAP_OPENNI_DEPTH_GENERATOR_REGISTRATION_ON});
  numbers(f, "videoio/generators", {double(CAP_OPENNI_DEPTH_GENERATOR | CAP_OPENNI_IMAGE_GENERATOR),
                                    double(CAP_INTELPERC_IMAGE_GENERATOR | CAP_INTELPERC_IR_GENERATOR),
                                    double(CAP_OBSENSOR_DEPTH_GENERATOR | CAP_OBSENSOR_IR_GENERATOR)});
}

void unavailable(Fixtures &f, const std::string &path) {
  VideoWriter writer(path, CAP_FFMPEG, VideoWriter::fourcc('M', 'J', 'P', 'G'), 12, {48, 32});
  VideoCapture capture(path, CAP_FFMPEG);
  Mat output;
  std::vector<double> values{double(writer.isOpened()), writer.get(VIDEOWRITER_PROP_QUALITY),
                             double(writer.set(VIDEOWRITER_PROP_QUALITY, 60)), double(writer.write(f.scene)),
                             double(capture.isOpened()), capture.get(CAP_PROP_FRAME_WIDTH),
                             double(capture.set(CAP_PROP_POS_FRAMES, 0)), double(capture.grab()),
                             double(capture.retrieve(output)), double(output.empty()), double(capture.read(output)),
                             double(output.empty()), double(capture.getExceptionMode()),
                             failure([&] { writer.getBackendName(); }), failure([&] { capture.getBackendName(); })};
  capture.setExceptionMode(true);
  values.push_back(capture.getExceptionMode());
  values.push_back(failure([&] { capture.open(path, CAP_FFMPEG); }));
  numbers(f, "videoio/unavailable", values);
  const int code = VideoWriter::fourcc('M', 'J', 'P', 'G');
  const std::vector<int> invalid{VIDEOWRITER_PROP_IS_COLOR};
  numbers(f, "videoio/invalid", {
      failure([&] { VideoWriter malformed(path, code, 12, {48, 32}, invalid); }),
      failure([&] { writer.open(path, code, 12, {48, 32}, invalid); }),
      double(writer.open(path, CAP_FFMPEG, code, 12, {48, 32}, std::vector<int>{}))});
}

void fileBackendByIndex(Fixtures &f) {
  // An explicit backend disables camera autodetection. Verify that CV_IMAGES has no index handler.
  const auto cameras = getCameraBackends();
  CV_Assert(std::find(cameras.begin(), cameras.end(), CAP_IMAGES) == cameras.end());
  const std::vector<int> options{CAP_PROP_FRAME_WIDTH, 43, CAP_PROP_FRAME_HEIGHT, 27};
  VideoCapture first(17, CAP_IMAGES), second(29, CAP_IMAGES, options);
  std::vector<double> results{double(first.isOpened()), double(second.isOpened()),
                              double(first.open(37, CAP_IMAGES)), double(second.open(41, CAP_IMAGES, options))};
  first.setExceptionMode(true);
  results.push_back(failure([&] { first.open(47, CAP_IMAGES); }));
  results.push_back(failure([&] { second.open(53, CAP_IMAGES, {CAP_PROP_FRAME_WIDTH}); }));
  numbers(f, "videoio/byIndex", results);
}

}  // namespace

void videoio(Fixtures &f) {
  // File backends ignore retrieve's channel. Echo it through a virtual capture instead.
  struct ChannelCapture : VideoCapture {
    bool retrieve(OutputArray dst, int flag) override {
      Mat_<int>({1, 1}, {flag}).copyTo(dst);
      return true;
    }
  } channel;
  VideoCapture &base = channel;
  std::vector<double> pixels;
  for (int flag : {0, 1, 5}) {
    Mat pixel;
    CV_Assert(base.retrieve(pixel, flag));
    pixels.push_back(pixel.at<int>(0));
  }
  numbers(f, "videoio/channels", pixels);
  registry(f);
  fileBackendByIndex(f);
  const MediaDirectory dir;
  unavailable(f, dir.file("absent.avi"));
  // Exercise backend selection on the reference host. Use a constant input so a
  // hardware JPEG implementation need only reproduce a single grey level.
#ifdef __APPLE__
  const auto automatic = dir.file("automatic.mov");
#else
  const auto automatic = dir.file("automatic.avi");
#endif
  const auto path = dir.file("clip.avi");
  const auto sequence = dir.file("frame%02d.png");
  const int code = VideoWriter::fourcc('M', 'J', 'P', 'G');
  const Size size(48, 32);
  const std::vector<int> options{VIDEOWRITER_PROP_IS_COLOR, 1};
  const Mat grey(size, CV_8UC3, Scalar::all(48));
  auto roundTrip = [&](VideoWriter &output, const std::string &filename) {
    CV_Assert(output.isOpened() && output.write(grey));
    output.release();
    VideoCapture reader(filename);
    Mat decoded;
    CV_Assert(reader.read(decoded));
    return decoded;
  };
  VideoWriter automaticWriter(automatic, code, 12, size);
  const Mat automaticFrame = roundTrip(automaticWriter, automatic);
  f.write("videoio/automatic", automaticFrame);
  const std::string ext = std::filesystem::path(automatic).extension().string();
  const auto second = dir.file("second" + ext), third = dir.file("third" + ext), fourth = dir.file("fourth" + ext);
  CV_Assert(automaticWriter.open(second, code, 12, size));
  CV_Assert(norm(roundTrip(automaticWriter, second), automaticFrame, NORM_INF) == 0);
  VideoWriter parameterized(third, code, 12, size, options);
  CV_Assert(norm(roundTrip(parameterized, third), automaticFrame, NORM_INF) == 0);
  CV_Assert(parameterized.open(fourth, code, 12, size, options));
  CV_Assert(norm(roundTrip(parameterized, fourth), automaticFrame, NORM_INF) == 0);

  // A dropped isColor parameter would make the MJPEG backend interpret the
  // one-channel frame as planar YUV and require three times the image height.
  const auto mono = dir.file("mono.avi");
  VideoWriter grayWriter;
  CV_Assert(grayWriter.open(mono, CAP_OPENCV_MJPEG, code, 12, size,
                            std::vector<int>{VIDEOWRITER_PROP_IS_COLOR, 0}));
  // OpenCV's mono MJPEG encoder magnifies the deviation from 128 by four.
  // Keep the block levels in range, away from platform-specific clipping.
  Mat plane(size, CV_8U, Scalar(116));
  plane(Rect(8, 8, 16, 8)).setTo(140);
  f.write("videoio/plane", plane);
  CV_Assert(grayWriter.write(plane));
  grayWriter.release();
  VideoCapture grayReader(mono, CAP_OPENCV_MJPEG);
  Mat decoded;
  CV_Assert(grayReader.read(decoded));
  f.write("videoio/grayFrame", decoded);

  // The image sequence backend preserves PNG's 16-bit samples.
  const auto deep = dir.file("deep%02d.png");
  const Mat samples = Mat_<ushort>({2, 3}, {1, 257, 513, 255, 32768, 65535});
  VideoWriter deepWriter(deep, CAP_IMAGES, 0, 0, samples.size(), false);
  CV_Assert(deepWriter.write(samples));
  deepWriter.release();
  VideoCapture deepReader(deep, CAP_IMAGES);
  CV_Assert(deepReader.read(decoded) && norm(decoded, samples, NORM_INF) == 0);
  f.write("videoio/deep", decoded);

  VideoWriter writer(path, CAP_OPENCV_MJPEG, code, 12, size, options), png;
  CV_Assert(writer.isOpened() && png.open(sequence, CAP_IMAGES, 0, 0, size, true));
  text(f, "videoio/writer", writer.getBackendName());
  CV_Assert(writer.set(VIDEOWRITER_PROP_QUALITY, 83));
  std::vector<double> properties{double(code), writer.get(VIDEOWRITER_PROP_QUALITY),
                                 failure([&] { writer.write(Mat::zeros(32, 47, CV_8UC3)); })};
  for (int i = 0; i < 3; ++i) {
    Mat frame(size, CV_8UC3, Scalar(12 + 30 * i, 143 - i * 27, 38 + i * 61));
    // Keep chroma inside the common range of the scalar and NEON MJPEG encoders.
    frame(Rect(i * 16, 0, 16, 16)).setTo(Scalar(144, 39 + i, 17));
    f.write("videoio/input" + std::to_string(i), frame);
    CV_Assert(writer.write(frame) && png.write(frame));
  }
  writer.release();
  png.release();
  CV_Assert(!writer.isOpened() && !png.isOpened());

  VideoCapture clip(path, CAP_OPENCV_MJPEG, {}), images;
  CV_Assert(clip.isOpened() && images.open(sequence, CAP_IMAGES));
  text(f, "videoio/reader", clip.getBackendName());
  for (auto property : {CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FRAME_COUNT, CAP_PROP_FPS, CAP_PROP_FOURCC})
    properties.push_back(clip.get(property));
  std::vector<int> ready;
  properties.push_back(failure([&] { VideoCapture::waitAny({clip}, ready, 123456); }));
  properties.push_back(failure([&] { VideoCapture::waitAny({clip, images}, ready); }));
  std::vector<Mat> frames, originals;
  for (int i = 0; i < 3; ++i) {
    Mat frame, original;
    if (i == 0) {
      CV_Assert(clip.grab() && clip.retrieve(frame, 0));
    } else {
      CV_Assert(clip.read(frame));
    }
    CV_Assert(images.read(original));
    f.write("videoio/frame" + std::to_string(i), frame);
    f.write("videoio/png" + std::to_string(i), original);
    frames.push_back(frame);
    originals.push_back(original);
    properties.push_back(clip.get(CAP_PROP_POS_FRAMES));
  }
  Mat end;
  CV_Assert(!clip.read(end) && end.empty() && clip.set(CAP_PROP_POS_FRAMES, 1));
  CV_Assert(clip.read(end));
  f.write("videoio/seek", end);
  numbers(f, "videoio/clip", properties);
  clip.release();
  images.release();
  CV_Assert(!clip.isOpened() && !images.isOpened());
  CV_Assert(images.open(sequence, CAP_IMAGES, {}) && images.read(end));
  images.release();
  // Each backend has a parameter that selects the first frame.
  auto startsWith = [&](VideoCapture &capture, const Mat &expected) {
    CV_Assert(capture.read(end) && norm(end, expected, NORM_INF) == 0);
  };
  VideoCapture selected(sequence, CAP_IMAGES, {CAP_PROP_IMAGE_SEQ_START, 2});
  startsWith(selected, originals[2]);
  CV_Assert(selected.open(sequence, CAP_IMAGES, {CAP_PROP_IMAGE_SEQ_START, 1}));
  startsWith(selected, originals[1]);
  CV_Assert(images.open(sequence, CAP_IMAGES) && images.set(CAP_PROP_POS_FRAMES, -1));
  startsWith(images, originals[0]);
  VideoCapture movie(path, CAP_OPENCV_MJPEG, {CAP_PROP_POS_FRAMES, 2});
  startsWith(movie, frames[2]);
  CV_Assert(movie.open(path, CAP_OPENCV_MJPEG, {CAP_PROP_POS_FRAMES, 1}));
  startsWith(movie, frames[1]);
}

}  // namespace generated
