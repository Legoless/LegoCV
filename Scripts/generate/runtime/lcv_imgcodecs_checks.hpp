// Input handling for the imgcodecs module.
#ifndef LCV_IMGCODECS_CHECKS_HPP
#define LCV_IMGCODECS_CHECKS_HPP

#include "lcv_runtime.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cctype>

namespace lcv {

/// PNG identifies an animation with an acTL chunk before the first IDAT. Inspect the
/// headers only. OpenCV still owns decoding, validation and frame composition.
struct ImageHeader {
  bool animated = false;
  bool monochrome = false;
  bool grayRaster = false;

  template <class Read> static ImageHeader inspect(Read read, bool needRange) {
    constexpr uchar signature[] = {137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 'I', 'H', 'D', 'R'};
    uchar header[33];
    if (!read(0, header, sizeof(header))) return {};
    // Big-endian Sun raster, 1 or 8 bits per pixel, no color map.
    constexpr uchar raster[] = {0x59, 0xa6, 0x6a, 0x95};
    constexpr uchar noMap[8]{};
    if (!std::memcmp(header, raster, sizeof(raster)) && !header[12] && !header[13] && !header[14] &&
        (header[15] == 1 || header[15] == 8) && !std::memcmp(header + 24, noMap, sizeof(noMap)))
      return {false, false, true};
    if (std::memcmp(header, signature, sizeof(signature))) return {};
    const bool gray = header[25] == 0;
    if (!gray && !needRange) return {};
    for (size_t offset = sizeof(header);;) {
      uchar chunk[8];
      if (!read(offset, chunk, sizeof(chunk)) || !std::memcmp(chunk + 4, "IDAT", 4) ||
          !std::memcmp(chunk + 4, "IEND", 4)) return {};
      const uint32_t length = uint32_t(chunk[0]) << 24 | chunk[1] << 16 | chunk[2] << 8 | chunk[3];
      if (length == 8 && !std::memcmp(chunk + 4, "acTL", 4)) {
        uchar count[4];
        if (!read(offset + 8, count, sizeof(count))) return {};
        return {count[0] || count[1] || count[2] || count[3] > 1, gray};
      }
      offset += size_t(length) + 12;
    }
  }

  static ImageHeader read(const std::string &name, bool needRange) {
    std::ifstream file(name, std::ios::binary);
    return inspect([&](size_t offset, uchar *data, size_t count) {
      return bool(file.seekg(offset).read(reinterpret_cast<char *>(data), count));
    }, needRange);
  }

  static ImageHeader read(const cv::Mat &bytes, bool needRange) {
    if (bytes.type() != CV_8U || !bytes.isContinuous()) return {};
    return inspect([&](size_t offset, uchar *data, size_t count) {
      if (offset > bytes.total() || bytes.total() - offset < count) return false;
      std::memcpy(data, bytes.data + offset, count);
      return true;
    }, needRange);
  }

  static ImageHeader read(const std::vector<uchar> &bytes, bool needRange) {
    return read(cv::Mat(bytes), needRange);
  }
};

/// OpenCV composes animated PNGs sequentially. Start the page reader at zero and
/// discard preceding frames only after composition. For grayscale PNGs the disposal
/// step needs single-channel rows even when the caller requests a color result.
struct ImageRead {
  int skip = 0;
  int conversion = -1;

  template <class Input> ImageRead(const Input &input, int &flags, int first = 0) {
    const int color = flags & (cv::IMREAD_COLOR_BGR | cv::IMREAD_COLOR_RGB);
    constexpr int keepType = cv::IMREAD_COLOR | cv::IMREAD_ANYCOLOR | cv::IMREAD_ANYDEPTH;
    const bool wantsColor = (color == cv::IMREAD_COLOR_BGR || color == cv::IMREAD_COLOR_RGB) &&
                            !(flags & cv::IMREAD_LOAD_GDAL) && (flags & keepType) != keepType;
    if (flags != cv::IMREAD_UNCHANGED && color == (cv::IMREAD_COLOR_BGR | cv::IMREAD_COLOR_RGB)) return;
    const auto header = ImageHeader::read(input, first > 0);
    // Without a color map OpenCV fills the intensity ramp only for a color decode.
    if (header.grayRaster && !wantsColor) {
      conversion = cv::COLOR_BGR2GRAY;
      flags = flags == cv::IMREAD_UNCHANGED ? cv::IMREAD_COLOR_BGR :
              (flags & ~(cv::IMREAD_COLOR_RGB | cv::IMREAD_ANYCOLOR | cv::IMREAD_LOAD_GDAL)) | cv::IMREAD_COLOR_BGR;
    }
    if (!header.animated) return;
    if (first > 0) skip = first;
    if (header.monochrome && wantsColor) {
      conversion = cv::COLOR_GRAY2BGR;
      flags &= ~(cv::IMREAD_COLOR_BGR | cv::IMREAD_COLOR_RGB);
    }
  }

  void includePrefix(int &start, int &count) const {
    if (!skip || count == 0) return;
    start = 0;
    if (count > 0) count = std::min(count, INT_MAX - skip) + skip;
  }

  void includePrefix(cv::Range &range) const {
    if (skip && range.end > range.start) range.start = 0;
  }

  void finish(cv::Mat &image) const {
    if (conversion >= 0 && !image.empty()) cv::cvtColor(image, image, conversion);
  }

  void finish(std::vector<cv::Mat> &pages, bool &ok) const {
    if (skip) {
      pages.erase(pages.begin(), pages.begin() + std::min(size_t(skip), pages.size()));
      ok = !pages.empty();
    }
    if (conversion >= 0)
      for (auto &page : pages) finish(page);
  }

  void finish(const cv::Mat &decoded, cv::Mat &dst) const {
    if (conversion < 0) return;
    if (decoded.empty()) {
      dst.release();
      return;
    }
    const int channels = conversion == cv::COLOR_GRAY2BGR ? 3 : 1;
    CV_Assert(dst.empty() || (dst.isContinuous() && dst.size == decoded.size && dst.depth() == decoded.depth() &&
                              dst.channels() == channels));
    cv::cvtColor(decoded, dst, conversion);
  }
};

/// Match findEncoder, including a zero in a counted string or punctuation after the suffix.
inline std::string extension(const std::string &name) {
  const char *dot = std::strrchr(name.c_str(), '.');
  std::string ext;
  if (dot)
    for (auto p = reinterpret_cast<const unsigned char *>(dot + 1); std::isalnum(*p) && ext.size() < 128; ++p)
      ext += char(std::tolower(*p));
  return ext;
}

/// A Sun raster row has an even number of bytes. cv::SunRasterEncoder::write takes all of them from the
/// image, so an odd row ends with a byte from behind it. Give those images a column of zeros to read.
/// OpenCV converts other depths into a tight matrix before writing, so do the same conversion here.
/// cv::PAMEncoder::write takes all rows at once and ignores the padding between them.
inline cv::Mat prepareRows(const std::string &name, const cv::Mat &image) {
  CV_Assert(image.dims <= 2);  // most encoders would write a file with a size of -1
  if (image.empty()) return image;
  const bool odd = image.cols % 2 && image.channels() % 2;
  if (!odd && image.isContinuous()) return image;
  const auto ext = extension(name);
  if (!image.isContinuous() && ext == "pam") return image.clone();
  if (!odd || (ext != "ras" && ext != "sr")) return image;
  CV_Assert(image.cols < INT_MAX);
  cv::Mat padded = cv::Mat::zeros(image.rows, image.cols + 1, CV_8UC(image.channels()));
  cv::Mat rows = padded.colRange(0, image.cols);
  image.convertTo(rows, CV_8U, image.depth() == CV_Bool ? 255 : 1);
  return rows;
}

inline bool animationFormat(const std::string &name) {
  const auto ext = extension(name);
  return ext == "gif" || ext == "png" || ext == "apng" || ext == "webp";
}

/// TIFF supports independent page sizes. Animation encoders use the first frame's layout.
inline bool framesFit(const std::string &name, const std::vector<cv::Mat> &frames) {
  if (frames.size() < 2 || !animationFormat(name)) return true;
  return std::all_of(frames.begin() + 1, frames.end(), [&](const cv::Mat &frame) {
    return frame.size == frames.front().size && frame.type() == frames.front().type();
  });
}

/// Animation encoders use the first frame's layout for later frames. WebP
/// also assumes that a four-channel frame has no padding between rows.
inline void prepareFrames(std::vector<cv::Mat> &frames) {
  for (auto &frame : frames) {
    CV_Assert(!frame.empty() && frame.dims == 2);
    CV_Assert(frame.channels() == 1 || frame.channels() == 3 || frame.channels() == 4);
    if (!frame.isContinuous()) frame = frame.clone();
  }
}

/// OpenCV forwards multiple GIF, PNG and WebP pages to its animation encoder.
/// TIFF handles each page separately and permits different shapes and types.
/// A list with one page is written like a single image.
inline void preparePages(const std::string &name, std::vector<cv::Mat> &pages) {
  for (const auto &page : pages) CV_Assert(page.dims <= 2);
  if (pages.size() == 1) pages[0] = prepareRows(name, pages[0]);
  if (pages.size() > 1 && animationFormat(name)) prepareFrames(pages);
}

/// The PNG encoder swaps the colors of the still image in place and ignores the padding of its rows.
/// It also turns three channels into four and then writes them as three.
inline void prepareStill(const std::string &name, cv::Animation &animation) {
  if (animation.still_image.empty() || animation.frames.size() < 2) return;
  const auto ext = extension(name);
  if (ext != "png" && ext != "apng") return;
  const auto &first = animation.frames.front();
  CV_Assert(animation.still_image.size == first.size && animation.still_image.type() == first.type());
  CV_Assert(animation.still_image.channels() != 3 && "PNG needs BGRA frames and a BGRA still_image");
  animation.still_image = animation.still_image.clone();
}

/// libpng finds the end of the XMP text with strlen, but a packet doesn't need to end with a zero.
inline void terminateText(const std::string &name, const std::vector<int> &types, std::vector<cv::Mat> &metadata) {
  const auto ext = extension(name);
  if (ext != "png" && ext != "apng") return;
  for (size_t i = 0; i < metadata.size(); ++i) {
    auto &text = metadata[i];
    if (types[i] != cv::IMAGE_METADATA_XMP || text.empty() || !text.isContinuous() || text.elemSize() != 1) continue;
    if (std::memchr(text.data, 0, text.total())) continue;
    CV_Assert(text.total() < INT_MAX);
    cv::Mat copy = cv::Mat::zeros(1, static_cast<int>(text.total()) + 1, text.type());
    std::memcpy(copy.data, text.data, text.total());
    text = copy;
  }
}

/// The GIF encoder takes its parameters in order. A fast quality keeps the size of the color table that an
/// earlier one set but fills in 256 colors, and error diffusion divides by zero with less than 64 colors.
/// This follows cv::GifEncoder::writeanimation.
inline bool validGif(const std::string &name, const std::vector<int> &params) {
  if (params.empty() || extension(name) != "gif") return true;
  bool fast = true, lowDither = false, transparency = true;
  int bits = 8;
  for (size_t i = 0; i + 1 < params.size(); i += 2) {
    const int value = params[i + 1];
    if (params[i] == cv::IMWRITE_GIF_QUALITY) {
      fast = value == cv::IMWRITE_GIF_FAST_NO_DITHER || value == cv::IMWRITE_GIF_FAST_FLOYD_DITHER;
      if (fast)
        lowDither = false;
      else
        bits = std::clamp(value, 3, 8);
    } else if (params[i] == cv::IMWRITE_GIF_DITHER) {
      fast = false;
      lowDither = value < 0;
    } else if (params[i] == cv::IMWRITE_GIF_TRANSPARENCY) {
      transparency = value > 0;
    }
  }
  if (transparency) bits = std::min(8, bits + 1);
  return fast ? bits == 8 : !lowDither || bits >= 6;
}

}  // namespace lcv

#endif
