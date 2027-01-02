#include "Media.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace generated {
namespace {

using namespace cv;

void same(const Mat &a, const Mat &b) {
  CV_Assert(a.type() == b.type() && a.size() == b.size() && norm(a, b, NORM_INF) == 0);
}

void damaged(Fixtures &f, const MediaDirectory &dir, const Mat &input, const std::vector<uchar> &png) {
  const auto path = dir.file("damaged.png");
  Mat existing = input.clone();
  imread(path, existing);
  same(existing, input);
  std::vector<double> results;
  // Truncate IHDR, then give the decoder a complete file with a damaged
  // compressed stream. The time of failure determines whether dst is released.
  CV_Assert(png.size() > 41 && std::string(png.begin() + 37, png.begin() + 41) == "IDAT");
  auto corrupt = png;
  corrupt[41] ^= 64;
  f.write("imgcodecs/corrupt", Mat(corrupt, true));
  for (const auto &data : {std::vector<uchar>(png.begin(), png.begin() + 24), corrupt}) {
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char *>(data.data()), data.size());
    existing = input.clone();
    imread(path, existing);
    if (!existing.empty()) same(existing, input);
    results.push_back(existing.empty());
    std::vector<int> types;
    std::vector<Mat> chunks;
    Mat image = imreadWithMetadata(path, types, chunks, IMREAD_COLOR_BGR);
    CV_Assert(image.empty() && types.empty() && chunks.empty());
    image = imdecodeWithMetadata(data, types, chunks, IMREAD_COLOR_BGR);
    CV_Assert(image.empty() && types.empty() && chunks.empty());
  }
  numbers(f, "imgcodecs/damaged", results);
}

void still(Fixtures &f, const MediaDirectory &dir, const std::string &format, const Mat &input,
           const std::vector<int> &params = {}) {
  const auto name = "imgcodecs/" + format;
  const auto path = dir.file("still." + format);
  std::vector<uchar> bytes;
  CV_Assert(haveImageWriter(path) && imencode("." + format, input, bytes, params));
  CV_Assert(imwrite(path, input, params) && haveImageReader(path));
  const Mat decoded = imdecode(bytes, IMREAD_UNCHANGED);
  CV_Assert(!decoded.empty());
  same(decoded, imread(path, IMREAD_UNCHANGED));
  f.write(name + "-encoded", Mat(bytes, true));
  f.write(name, decoded);
  if (format == "png") {
    damaged(f, dir, input, bytes);
    Mat existing(input.size(), input.type());
    imread(path, existing, IMREAD_COLOR_RGB | IMREAD_IGNORE_ORIENTATION);
    f.write(name + "-rgb", existing);
    f.write(name + "-gray", imread(path, IMREAD_GRAYSCALE));
    same(input, imread(path));
  }
}

void pages(Fixtures &f, const MediaDirectory &dir, const std::vector<Mat> &images) {
  const std::string path = dir.file("pages.tif");
  const std::vector<int> params{IMWRITE_TIFF_COMPRESSION, IMWRITE_TIFF_COMPRESSION_NONE};
  std::vector<uchar> encoded;
  CV_Assert(imwritemulti(path, images, params) && imencodemulti(".tif", images, encoded, params));
  f.write("imgcodecs/pages", Mat(encoded, true));
  std::vector<Mat> all, slice, decoded;
  CV_Assert(imreadmulti(path, all) && imreadmulti(path, slice, 1, 2));
  CV_Assert(imdecodemulti(encoded, IMREAD_UNCHANGED, decoded, Range(1, 3)));
  CV_Assert(all.size() == images.size() && slice.size() == 2 && decoded.size() == 2);
  for (size_t i = 0; i < all.size(); ++i) {
    same(all[i], images[i]);
    if (i > 0) {
      same(all[i], slice[i - 1]);
      same(all[i], decoded[i - 1]);
    }
    f.write("imgcodecs/page" + std::to_string(i), all[i]);
  }
  numbers(f, "imgcodecs/count", {double(imcount(path))});
  // A range that stops before the last page.
  decoded.clear();
  CV_Assert(imdecodemulti(encoded, IMREAD_UNCHANGED, decoded, Range(1, 2)) && decoded.size() == 1);
  same(decoded[0], all[1]);

  // TIFF gives each page its own directory. Page sizes can differ.
  const std::vector<Mat> mixed{images[0], images[1](Rect(1, 2, 6, 5)).clone()};
  CV_Assert(imencodemulti(".tiff", mixed, encoded, params));
  decoded.clear();
  CV_Assert(imdecodemulti(encoded, IMREAD_UNCHANGED, decoded) && decoded.size() == mixed.size());
  same(decoded[0], mixed[0]);
  same(decoded[1], mixed[1]);
  f.write("imgcodecs/smallPage", decoded[1]);

  // The multipage WebP path delegates to the animation encoder with 1 s per frame.
  const std::vector<int> lossless{IMWRITE_WEBP_QUALITY, 101};
  const auto webp = dir.file("pages.WEBP");
  CV_Assert(imencodemulti(".WEBP", images, encoded, lossless) && imwritemulti(webp, images, lossless));
  f.write("imgcodecs/webpPages", Mat(encoded, true));
  Animation movie;
  CV_Assert(imreadanimation(webp, movie) && movie.frames.size() == images.size());
  CV_Assert(movie.still_image.empty() && movie.durations.size() == images.size());
  numbers(f, "imgcodecs/webpPageInfo", {double(movie.loop_count), movie.bgcolor[0], movie.bgcolor[1],
                                        movie.bgcolor[2], movie.bgcolor[3]});
  for (size_t i = 0; i < images.size(); ++i) {
    CV_Assert(movie.durations.at(i) == 1000);
    f.write("imgcodecs/webpPage" + std::to_string(i), movie.frames[i]);
  }
}

void animation(Fixtures &f, const MediaDirectory &dir, const std::vector<Mat> &images, const std::string &format) {
  Animation input(3, Scalar(10, 20, 30, 255));
  input.frames = images;
  input.durations = {40, 120, 70};
  if (format == "png") {
    for (size_t i = 0; i < images.size(); ++i)
      cvtColor(images[i], input.frames[i], COLOR_BGR2BGRA);
    input.still_image = input.frames[1].clone();
  }
  const std::vector<int> params = format == "webp" ? std::vector<int>{IMWRITE_WEBP_QUALITY, 101} : std::vector<int>{};
  const auto path = dir.file("frames." + format);
  const auto name = "imgcodecs/animation-" + format;
  std::vector<uchar> bytes;
  CV_Assert(imwriteanimation(path, input, params));
  if (format == "png") input.still_image = input.frames[1].clone();
  CV_Assert(imencodeanimation("." + format, input, bytes, params));
  f.write(name + "-encoded", Mat(bytes, true));
  Animation all, part;
  CV_Assert(imreadanimation(path, all) && imdecodeanimation(bytes, part, 1, 2));
  CV_Assert(all.frames.size() == images.size() && part.frames.size() == 2);
  CV_Assert(all.bgcolor == part.bgcolor && all.loop_count == part.loop_count);
  std::vector<double> fields{double(all.loop_count), all.bgcolor[0], all.bgcolor[1], all.bgcolor[2], all.bgcolor[3]};
  for (size_t i = 0; i < all.frames.size(); ++i) {
    fields.push_back(all.durations.at(i));
    if (i > 0) {
      same(all.frames[i], part.frames[i - 1]);
      CV_Assert(part.durations.at(i - 1) == all.durations[i]);
    }
    f.write(name + std::to_string(i), all.frames[i]);
  }
  numbers(f, name, fields);
  // Only the middle frame, which both the start and the count select.
  Animation fromFile, fromBytes;
  CV_Assert(imreadanimation(path, fromFile, 1, 1) && imdecodeanimation(bytes, fromBytes, 1, 1));
  for (const auto &middle : {fromFile, fromBytes}) {
    CV_Assert(middle.frames.size() == 1 && middle.durations == std::vector<int>{all.durations[1]});
    same(middle.frames[0], all.frames[1]);
  }
  if (!all.still_image.empty()) {
    same(all.still_image, part.still_image);
    same(all.still_image, input.frames[1]);
    f.write(name + "-still", all.still_image);
  }
}

unsigned checksum(const uchar *data, size_t size) {
  unsigned crc = ~0u;
  for (size_t i = 0; i < size; ++i) {
    crc ^= data[i];
    for (int bit = 0; bit < 8; ++bit) crc = (crc >> 1) ^ (crc & 1 ? 0xedb88320u : 0);
  }
  return ~crc;
}

// Three grayscale frames, each of which is cleared before the next. OpenCV 5.1.0 clears the wrong bytes
// if the result has color, so convert the grayscale result instead.
void grayAnimation(Fixtures &f) {
  Animation input;
  for (int i = 0; i < 3; ++i) {
    Mat frame(8, 16, CV_8U);
    for (int y = 0; y < 8; ++y)
      for (int x = 0; x < 16; ++x) frame.at<uchar>(y, x) = uchar(40 + 9 * x + 5 * y);
    if (i > 0) frame(Rect(3 + i, 2, 4, 6)).setTo(255 - 70 * i);
    input.frames.push_back(frame);
    input.durations.push_back(50);
  }
  std::vector<uchar> bytes;
  CV_Assert(imencodeanimation(".png", input, bytes));
  auto number = [&](size_t at) { return unsigned(bytes[at]) << 24 | bytes[at + 1] << 16 | bytes[at + 2] << 8 | bytes[at + 3]; };
  int controls = 0;
  for (size_t at = 8; at + 12 <= bytes.size(); at += number(at) + 12) {
    if (std::string(bytes.begin() + at + 4, bytes.begin() + at + 8) != "fcTL") continue;
    CV_Assert(number(at) == 26 && at + 38 <= bytes.size());
    bytes[at + 8 + 24] = 1;  // APNG_DISPOSE_OP_BACKGROUND
    bytes[at + 8 + 25] = 0;  // APNG_BLEND_OP_SOURCE
    const unsigned crc = checksum(&bytes[at + 4], 30);
    for (int i = 0; i < 4; ++i) bytes[at + 8 + 26 + i] = uchar(crc >> (24 - 8 * i));
    ++controls;
  }
  CV_Assert(controls == 3);
  f.write("imgcodecs/grayAnimation", Mat(bytes, true));
  std::vector<Mat> frames;
  CV_Assert(imdecodemulti(bytes, IMREAD_GRAYSCALE, frames) && frames.size() == 3);
  CV_Assert(frames[2].at<uchar>(0, 0) == 0 && frames[0].channels() == 1);
  for (int i = 0; i < 3; ++i) {
    Mat color;
    cvtColor(frames[i], color, COLOR_GRAY2BGR);
    f.write("imgcodecs/grayFrame" + std::to_string(i), frames[i]);
    f.write("imgcodecs/colorFrame" + std::to_string(i), color);
  }
}

void readDefaults(Fixtures &f, const MediaDirectory &dir, const Mat &input, const Mat &mono) {
  // The full TIFF overload defaults to BGR. The range overload keeps grayscale.
  const auto path = dir.file("gray.tif");
  const Mat opposite = Scalar::all(255) - mono;
  CV_Assert(imwritemulti(path, std::vector<Mat>{mono, opposite}));
  std::vector<Mat> all, slice;
  CV_Assert(imreadmulti(path, all) && imreadmulti(path, slice, 1, 1));
  CV_Assert(all.size() == 2 && slice.size() == 1 && all[1].channels() == 3 && slice[0].channels() == 1);
  f.write("imgcodecs/grayPage0", all[0]);
  f.write("imgcodecs/grayPage1", all[1]);
  f.write("imgcodecs/graySlice", slice[0]);

  // A little-endian TIFF directory with one EXIF tag, Orientation = 6.
  const std::vector<uchar> exif{'I', 'I', 42, 0, 8, 0, 0, 0, 1, 0, 18, 1, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0};
  const Mat pixels = input.rowRange(0, 5);
  std::vector<uchar> encoded;
  const std::vector<Mat> chunks{Mat(exif, true)};
  CV_Assert(imencodeWithMetadata(".png", pixels, {IMAGE_METADATA_EXIF}, chunks, encoded));
  std::vector<int> types;
  std::vector<Mat> output;
  const Mat oriented = imdecodeWithMetadata(encoded, types, output, IMREAD_COLOR_RGB);
  CV_Assert(oriented.rows == pixels.cols && oriented.cols == pixels.rows);
  CV_Assert(types == std::vector<int>{IMAGE_METADATA_EXIF} && output.size() == 1);
  f.write("imgcodecs/exif", output[0]);
  f.write("imgcodecs/oriented", oriented);
  f.write("imgcodecs/unrotated", imdecode(encoded, IMREAD_COLOR_RGB | IMREAD_IGNORE_ORIENTATION));
}

void metadata(Fixtures &f, const MediaDirectory &dir, const Mat &input) {
  const auto path = dir.file("metadata.png");
  const std::vector<int> types{IMAGE_METADATA_CICP, IMAGE_METADATA_XMP};
  const std::vector<uchar> cicp{1, 13, 0, 1};
  const char xmp[] = "<x:xmpmeta>sample</x:xmpmeta>";
  const std::vector<Mat> chunks{Mat(cicp, true), Mat(std::vector<uchar>(xmp, xmp + sizeof(xmp)), true)};
  std::vector<uchar> encoded;
  CV_Assert(imwriteWithMetadata(path, input, types, chunks));
  CV_Assert(imencodeWithMetadata(".png", input, types, chunks, encoded));
  f.write("imgcodecs/metadata", Mat(encoded, true));
  std::vector<int> fileTypes, memoryTypes;
  std::vector<Mat> fileChunks, memoryChunks;
  const auto image = imreadWithMetadata(path, fileTypes, fileChunks, IMREAD_COLOR_RGB);
  same(image, imdecodeWithMetadata(encoded, memoryTypes, memoryChunks, IMREAD_COLOR_RGB));
  CV_Assert(fileTypes == memoryTypes && fileTypes.size() == 2 && fileChunks.size() == memoryChunks.size());
  numbers(f, "imgcodecs/types", {double(fileTypes[0]), double(fileTypes[1])});
  for (size_t i = 0; i < fileTypes.size(); ++i) {
    same(fileChunks[i], memoryChunks[i]);
    f.write("imgcodecs/chunk" + std::to_string(i), fileChunks[i]);
  }

  // The same image and chunks with other compression settings.
  const std::vector<int> settings{IMWRITE_PNG_COMPRESSION, 0, IMWRITE_PNG_FILTER, IMWRITE_PNG_FILTER_PAETH};
  std::vector<uchar> configured;
  CV_Assert(imencodeWithMetadata(".png", input, types, chunks, configured, settings) && configured != encoded);
  CV_Assert(imwriteWithMetadata(path, input, types, chunks, settings));
  std::ifstream file(path, std::ios::binary);
  CV_Assert(configured == std::vector<uchar>(std::istreambuf_iterator<char>(file), {}));
  f.write("imgcodecs/metadataSettings", Mat(configured, true));

  const Mat part = input(Rect(1, 2, 5, 4)).clone();
  CV_Assert(imencode(".pam", part, encoded));
  same(imdecode(encoded, IMREAD_UNCHANGED), part);
  f.write("imgcodecs/pamRegion", Mat(encoded, true));
}

// Sun raster rows have an even number of bytes. The 5.1.0 encoder takes the padding byte from
// behind the row, so the reference keeps a column of zeros there.
void oddRaster(Fixtures &f, const Mat &input) {
  auto encode = [&](const std::string &name, const Mat &image) {
    Mat padded = Mat::zeros(image.rows, image.cols + 1, image.type());
    image.copyTo(padded.colRange(0, image.cols));
    std::vector<uchar> bytes;
    CV_Assert(image.cols * image.channels() % 2 == 1);
    CV_Assert(imencode(".ras", padded.colRange(0, image.cols), bytes));
    // Read as a grey image, a file without a color map is all black in OpenCV 5.1.0.
    Mat decoded = imdecode(bytes, IMREAD_COLOR_BGR);
    if (image.channels() == 1) extractChannel(decoded, decoded, 0);
    same(decoded, image);
    f.write("imgcodecs/" + name, Mat(bytes, true));
    f.write("imgcodecs/" + name + "Pixels", decoded);
  };
  const Mat color = input(Rect(1, 2, 5, 4));
  Mat gray;
  extractChannel(color, gray, 1);
  encode("rasColor", color);
  encode("rasGray", gray);
  Mat mask;
  threshold(gray, mask, 24, 255, THRESH_BINARY);
  CV_Assert(countNonZero(mask) > 0 && size_t(countNonZero(mask)) < mask.total());
  encode("rasBool", mask);
}

}  // namespace

void imgcodecs(Fixtures &f) {
  const MediaDirectory dir;
  const Mat patch = f.scene(Rect(5, 3, 8, 8)).clone();
  // Cross a PBM byte boundary and include both zero and nonzero samples.
  Mat mono(5, 11, CV_8U);
  for (int y = 0; y < mono.rows; ++y)
    for (int x = 0; x < mono.cols; ++x)
      mono.at<uchar>(y, x) = (x + y) % 3 == 0 ? 0 : uchar(20 * x + 3 * y + 1);
  Mat floating;
  patch.convertTo(floating, CV_32F, 1.0 / 128);
  f.write("imgcodecs/mono", mono);
  f.write("imgcodecs/float", floating);
  still(f, dir, "jpg", patch, {IMWRITE_JPEG_QUALITY, 68, IMWRITE_JPEG_PROGRESSIVE, 1});
  still(f, dir, "png", patch, {IMWRITE_PNG_COMPRESSION, 7, IMWRITE_PNG_STRATEGY, IMWRITE_PNG_STRATEGY_RLE,
                                 IMWRITE_PNG_FILTER, IMWRITE_PNG_FAST_FILTERS});
  Mat deep;
  patch.convertTo(deep, CV_16U, 257);
  std::vector<uchar> deepPNG;
  CV_Assert(imencode(".png", deep, deepPNG));
  f.write("imgcodecs/deep", imdecode(deepPNG, IMREAD_ANYDEPTH | IMREAD_COLOR_RGB));
  f.write("imgcodecs/deep-encoded", Mat(deepPNG, true));
  still(f, dir, "webp", patch, {IMWRITE_WEBP_QUALITY, 101});
  still(f, dir, "tif", patch, {IMWRITE_TIFF_COMPRESSION, IMWRITE_TIFF_COMPRESSION_NONE});
  for (auto format : {"bmp", "ras", "gif", "ppm", "pnm"}) still(f, dir, format, patch);
  still(f, dir, "pbm", mono);
  still(f, dir, "pgm", mono, {IMWRITE_PXM_BINARY, 0});
  still(f, dir, "pam", patch, {IMWRITE_PAM_TUPLETYPE, IMWRITE_PAM_FORMAT_RGB});
  still(f, dir, "pfm", floating);
  still(f, dir, "hdr", floating, {IMWRITE_HDR_COMPRESSION, IMWRITE_HDR_COMPRESSION_NONE});
  std::vector<Mat> frames{patch, f.scene(Rect(18, 14, 8, 8)).clone(), f.scene(Rect(51, 40, 8, 8)).clone()};
  pages(f, dir, frames);
  grayAnimation(f);
  for (auto format : {"gif", "png", "webp"}) animation(f, dir, frames, format);
  metadata(f, dir, patch);
  oddRaster(f, patch);
  readDefaults(f, dir, patch, mono);
  numbers(f, "imgcodecs/options", {IMWRITE_PNG_COMPRESSION, IMWRITE_JPEG_SAMPLING_FACTOR_422,
          IMWRITE_TIFF_COMPRESSION_LZW, IMWRITE_TIFF_PREDICTOR_HORIZONTAL, IMWRITE_TIFF_RESOLUTION_UNIT_INCH,
          IMWRITE_EXR_TYPE_HALF, IMWRITE_EXR_COMPRESSION_ZIP, IMWRITE_PNG_STRATEGY_RLE, IMWRITE_PNG_FAST_FILTERS,
          IMWRITE_PAM_FORMAT_RGB,
          IMWRITE_WEBP_LOSSLESS_ON, IMWRITE_HDR_COMPRESSION_RLE, IMWRITE_BMP_COMPRESSION_BITFIELDS,
          IMWRITE_GIF_COLORTABLE_SIZE_32, IMAGE_METADATA_CICP});
  numbers(f, "imgcodecs/codecKeys", {
      IMWRITE_TIFF_RESUNIT, IMWRITE_TIFF_XDPI, IMWRITE_TIFF_YDPI, IMWRITE_JPEGXL_QUALITY, IMWRITE_JPEGXL_EFFORT,
      IMWRITE_JPEGXL_DISTANCE, IMWRITE_JPEGXL_DECODING_SPEED, IMWRITE_TIFF_COMPRESSION_CCITTRLE,
      IMWRITE_TIFF_COMPRESSION_CCITTFAX3, IMWRITE_TIFF_COMPRESSION_CCITTFAX4, IMWRITE_TIFF_COMPRESSION_CCITTRLEW,
      IMWRITE_TIFF_COMPRESSION_PACKBITS, IMWRITE_TIFF_COMPRESSION_THUNDERSCAN, IMWRITE_TIFF_COMPRESSION_PIXARFILM,
      IMWRITE_TIFF_COMPRESSION_PIXARLOG, IMWRITE_TIFF_COMPRESSION_SGILOG, IMWRITE_TIFF_COMPRESSION_SGILOG24,
      IMWRITE_TIFF_COMPRESSION_CCITT_T4, IMWRITE_TIFF_COMPRESSION_CCITT_T6});
}

}  // namespace generated
