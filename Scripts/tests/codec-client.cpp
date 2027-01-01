// The app and OpenCV exchange images in both directions. The app links its own
// codec versions, including libjpeg's default ABI (62, unlike OpenCV's 70).
#include <opencv2/imgcodecs.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <jpeglib.h>
#include <png.h>
#include <webp/decode.h>
#include <webp/encode.h>
#include <zlib.h>

using Bytes = std::vector<unsigned char>;
constexpr int side = 8;
constexpr int stride = side * 3;

Bytes jpeg(const Bytes& pixels) {
    jpeg_compress_struct c{};
    jpeg_error_mgr errors;
    c.err = jpeg_std_error(&errors);
    jpeg_create_compress(&c);
    unsigned char* encoded = nullptr;
    unsigned long count = 0;
    jpeg_mem_dest(&c, &encoded, &count);
    c.image_width = c.image_height = side;
    c.input_components = 3;
    c.in_color_space = JCS_RGB;
    jpeg_set_defaults(&c);
    jpeg_set_quality(&c, 100, true);
    jpeg_start_compress(&c, true);
    while (c.next_scanline < side) {
        auto row = const_cast<JSAMPROW>(pixels.data() + stride * c.next_scanline);
        CV_Assert(jpeg_write_scanlines(&c, &row, 1) == 1);
    }
    jpeg_finish_compress(&c);
    jpeg_destroy_compress(&c);
    Bytes result(encoded, encoded + count);
    std::free(encoded);
    return result;
}

Bytes readJPEG(const Bytes& encoded) {
    jpeg_decompress_struct d{};
    jpeg_error_mgr errors;
    d.err = jpeg_std_error(&errors);
    jpeg_create_decompress(&d);
    jpeg_mem_src(&d, encoded.data(), encoded.size());
    CV_Assert(jpeg_read_header(&d, true) == JPEG_HEADER_OK);
    CV_Assert(jpeg_start_decompress(&d));
    CV_Assert(d.output_width == side && d.output_height == side && d.output_components == 3);
    Bytes pixels(stride * side);
    while (d.output_scanline < side) {
        auto row = pixels.data() + stride * d.output_scanline;
        CV_Assert(jpeg_read_scanlines(&d, &row, 1) == 1);
    }
    CV_Assert(jpeg_finish_decompress(&d));
    jpeg_destroy_decompress(&d);
    return pixels;
}

int main() {
    CV_Assert(std::strcmp(zlibVersion(), "1.3.1") == 0);
    CV_Assert(png_access_version_number() == 10656);
    CV_Assert(WebPGetEncoderVersion() == 0x010500 && WebPGetDecoderVersion() == 0x010500);
    static_assert(LIBJPEG_TURBO_VERSION_NUMBER == 3001003 && JPEG_LIB_VERSION == 62);

    const cv::Mat image(side, side, CV_8UC3, cv::Scalar(31, 83, 197));
    Bytes rgb;
    for (int i = 0; i < side * side; ++i) rgb.insert(rgb.end(), {197, 83, 31});
    uLongf compressedSize = compressBound(rgb.size()), restoredSize = rgb.size();
    Bytes compressed(compressedSize), restored(restoredSize);
    CV_Assert(compress(compressed.data(), &compressedSize, rgb.data(), rgb.size()) == Z_OK);
    CV_Assert(uncompress(restored.data(), &restoredSize, compressed.data(), compressedSize) == Z_OK);
    CV_Assert(restored == rgb);

    for (const cv::String ext : {".png", ".jpg", ".webp"}) {
        Bytes fromOpenCV, fromApp, decoded;
        CV_Assert(cv::imencode(ext, image, fromOpenCV));
        if (ext == ".png") {
            png_image png{};
            png.version = PNG_IMAGE_VERSION;
            png.width = png.height = side;
            png.format = PNG_FORMAT_RGB;
            png_alloc_size_t size = 0;
            CV_Assert(png_image_write_to_memory(&png, nullptr, &size, 0, rgb.data(), 0, nullptr));
            fromApp.resize(size);
            CV_Assert(png_image_write_to_memory(&png, fromApp.data(), &size, 0, rgb.data(), 0, nullptr));
            fromApp.resize(size);
            CV_Assert(png_image_begin_read_from_memory(&png, fromOpenCV.data(), fromOpenCV.size()));
            CV_Assert(png.width == side && png.height == side);
            png.format = PNG_FORMAT_RGB;
            decoded.resize(rgb.size());
            CV_Assert(png_image_finish_read(&png, nullptr, decoded.data(), 0, nullptr));
            png_image_free(&png);
        } else if (ext == ".jpg") {
            fromApp = jpeg(rgb);
            decoded = readJPEG(fromOpenCV);
        } else {
            unsigned char* encoded = nullptr;
            auto size = WebPEncodeLosslessRGB(rgb.data(), side, side, stride, &encoded);
            CV_Assert(size > 0);
            fromApp.assign(encoded, encoded + size);
            WebPFree(encoded);
            int width, height;
            auto pixels = WebPDecodeRGB(fromOpenCV.data(), fromOpenCV.size(), &width, &height);
            CV_Assert(pixels && width == side && height == side);
            decoded.assign(pixels, pixels + rgb.size());
            WebPFree(pixels);
        }
        // JPEG rounds during RGB to YCbCr conversion and back.
        const int tolerance = ext == ".jpg" ? 2 : 0;
        CV_Assert(cv::norm(cv::imdecode(fromApp, cv::IMREAD_COLOR), image, cv::NORM_INF) <= tolerance);
        CV_Assert(cv::norm(decoded, rgb, cv::NORM_INF) <= tolerance);
        std::printf("%s passed in both directions\n", ext.c_str());
    }
}
