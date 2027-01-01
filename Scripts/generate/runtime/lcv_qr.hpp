#pragma once

#include "lcv_runtime.hpp"
#include <opencv2/objdetect.hpp>
#if __has_include(<iconv.h>)
#include <iconv.h>
#endif

namespace lcv {

inline bool validQRMode(cv::QRCodeEncoder::EncodeMode mode) {
  using QR = cv::QRCodeEncoder;
  return mode == QR::MODE_AUTO || mode == QR::MODE_NUMERIC || mode == QR::MODE_ALPHANUMERIC ||
         mode == QR::MODE_BYTE || mode == QR::MODE_ECI || mode == QR::MODE_KANJI || mode == QR::MODE_STRUCTURED_APPEND;
}

// Swift strings arrive as UTF-8. Only Kanji mode requires two-byte Shift JIS
// characters. Single-byte ASCII and half-width kana are not QR Kanji codes.
inline std::string qrKanji(std::string &text) {
#if __has_include(<iconv.h>)
  std::string bytes(text.size(), '\0');
  char *in = text.data(), *out = bytes.data();
  size_t left = text.size(), space = bytes.size();
  iconv_t converter = iconv_open("SHIFT_JIS", "UTF-8");
  if (converter == reinterpret_cast<iconv_t>(-1))
    fail(cv::Error::StsNotImplemented, "QR Kanji needs a Shift JIS converter", "QRCodeEncoder.encode");
  const size_t result = iconv(converter, &in, &left, &out, &space);
  iconv_close(converter);
  bytes.resize(bytes.size() - space);
  if (result != 0 || left || bytes.size() % 2)
    fail(cv::Error::StsBadArg, "QR Kanji requires two-byte Shift JIS characters", "QRCodeEncoder.encode");
  for (size_t i = 0; i < bytes.size(); i += 2) {
    const int pair = (uchar(bytes[i]) << 8) | uchar(bytes[i + 1]);
    if (!((pair >= 0x8140 && pair <= 0x9ffc) || (pair >= 0xe040 && pair <= 0xebbf)))
      fail(cv::Error::StsBadArg, "Character outside the QR Kanji ranges", "QRCodeEncoder.encode");
  }
  return bytes;
#else
  fail(cv::Error::StsNotImplemented, "QR Kanji needs a Shift JIS converter", "QRCodeEncoder.encode");
#endif
}

// In 5.1 the numeric and alphanumeric writers can return an all-white image
// on invalid input. Check before encoding, including embedded zero bytes.
inline std::string qrText(std::string text, cv::QRCodeEncoder::EncodeMode mode) {
  using QR = cv::QRCodeEncoder;
  if (mode == QR::MODE_NUMERIC && text.find_first_not_of("0123456789") != std::string::npos)
    fail(cv::Error::StsBadArg, "Numeric QR text must contain only ASCII digits", "QRCodeEncoder.encode");
  if (mode == QR::MODE_ALPHANUMERIC &&
      text.find_first_not_of("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:") != std::string::npos)
    fail(cv::Error::StsBadArg, "Character outside the alphanumeric QR alphabet", "QRCodeEncoder.encode");
  if (mode == QR::MODE_KANJI) return qrKanji(text);
  return text;
}

}  // namespace lcv
