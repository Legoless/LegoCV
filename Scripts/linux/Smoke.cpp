#include "Bridge.h"
#include <opencv2/opencv.hpp>
#include <opencv2/ptcloud.hpp>
#include <opencv2/videoio/registry.hpp>

namespace {
template <typename F> int checked(F body) noexcept {
    try { return body(); }
    catch (const cv::Exception &error) { return error.code; }
    catch (...) { return -1; }
}
}

int gray(int empty) {
    return checked([&] {
        cv::Mat source, mono, resized;
        if (!empty) source = cv::Mat(120, 160, CV_8UC3, cv::Scalar(10, 20, 30));
        cv::cvtColor(source, mono, cv::COLOR_BGR2GRAY);
        cv::resize(mono, resized, cv::Size(80, 60));
        CV_Assert(resized.size() == cv::Size(80, 60));
        return resized.at<unsigned char>(30, 40);
    });
}

int corners() {
    return checked([] {
        cv::Mat image = cv::Mat::zeros(240, 320, CV_8U), descriptors;
        cv::rectangle(image, cv::Rect(80, 60, 160, 120), cv::Scalar(255), cv::FILLED);
        std::vector<cv::KeyPoint> points;
        cv::ORB::create(100)->detectAndCompute(image, cv::noArray(), points, descriptors);
        CV_Assert(descriptors.rows == static_cast<int>(points.size()) && descriptors.cols == 32);
        return descriptors.rows;
    });
}

int roundTrip(const char *extension) {
    return checked([&] {
        cv::Mat image(32, 32, CV_8UC3, cv::Scalar(10, 20, 30));
        std::vector<unsigned char> data;
        CV_Assert(cv::imencode(extension, image, data));
        auto decoded = cv::imdecode(data, cv::IMREAD_COLOR);
        return static_cast<int>(cv::norm(image, decoded, cv::NORM_INF));
    });
}

int rotation() {
    return checked([] {
        cv::Mat matrix;
        cv::Rodrigues(cv::Vec3d(0, 0, 0), matrix);
        return cv::norm(matrix, cv::Mat::eye(3, 3, CV_64F), cv::NORM_INF) == 0;
    });
}

int bounds() {
    return checked([] {
        std::vector<cv::Point3f> points{{1, 2, 3}, {4, 5, -6}};
        cv::Mat low, high;
        cv::boundingBox3D(points, low, high);
        return low.at<float>(2) == -6 && high.at<float>(2) == 3;
    });
}

int blob() {
    return checked([] {
        cv::Mat image(2, 2, CV_8UC3, cv::Scalar(10, 20, 30));
        auto input = cv::dnn::blobFromImage(image);
        return input.dims == 4 && input.total() == 12 && input.ptr<float>()[0] == 10;
    });
}

int backends() {
    return checked([] {
        return cv::videoio_registry::hasBackend(cv::CAP_V4L2) &&
               cv::videoio_registry::hasBackend(cv::CAP_OPENCV_MJPEG);
    });
}
