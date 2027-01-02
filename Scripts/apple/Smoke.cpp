// Extra checks for the XCFramework, run from a disposable copy of the Swift package.
#include "CLegoCV.h"
#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/filesystem.hpp>
#include <opencv2/ptcloud.hpp>
#include <opencv2/videoio/registry.hpp>
#include <cstdio>

#if defined(HAVE_OPENCV_HIGHGUI) || __has_include(<opencv2/ptcloud/viz3d.hpp>) || __has_include(<opencv2/highgui.hpp>)
#error The Apple package must not expose window APIs
#endif

extern "C" int checkAppleOpenCV(const char* fixture) noexcept {
    try {
        CV_Assert(cv::getVersionString() == CV_VERSION);
        CV_Assert(cv::videoio_registry::isBackendBuiltIn(cv::CAP_AVFOUNDATION));
        CV_Assert(cv::utils::fs::exists(fixture));

        const cv::Mat image(12, 16, CV_8UC3, cv::Scalar(10, 20, 30));
        for (const cv::String ext : {".jpg", ".png", ".webp", ".tiff"}) {
            std::vector<uchar> encoded;
            CV_Assert(cv::imencode(ext, image, encoded));
            const auto decoded = cv::imdecode(encoded, cv::IMREAD_COLOR);
            CV_Assert(decoded.size() == image.size() && decoded.type() == image.type());
            // JPEG rounds when converting from BGR to YCbCr and back.
            CV_Assert(cv::norm(image, decoded, cv::NORM_INF) <= (ext == ".jpg" ? 2 : 0));
        }

        const auto blob = cv::dnn::blobFromImage(image, 0.5);
        CV_Assert(blob.dims == 4 && blob.size[1] == 3 && blob.ptr<float>()[0] == 5);
        const std::vector<cv::Point> triangle{{0, 0}, {3, 0}, {0, 4}};
        CV_Assert(cv::contourArea(triangle) == 6);
        const std::vector<cv::Point3f> points{{0, 0, 0}, {0, 0, 2}, {0, 0, 4}};
        CV_Assert(cv::estimateMedianSpacing(points) == 2);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
    } catch (...) {
        std::fprintf(stderr, "Unexpected exception from OpenCV\n");
    }
    return 1;
}
