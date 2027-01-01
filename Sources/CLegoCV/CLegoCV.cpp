#include "CLegoCV.h"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features.hpp>
#include <atomic>
#include <cstdlib>
#include <string>

struct lcv_mat {
    cv::Mat m;
    static std::atomic<int64_t> live;
    lcv_mat() { ++live; }
    explicit lcv_mat(cv::Mat x) : m(std::move(x)) { ++live; }
    ~lcv_mat() { --live; }
};
std::atomic<int64_t> lcv_mat::live{0};

namespace {
thread_local std::string tlMessage, tlFunction;

lcv_status record() noexcept {
    try {
        try { throw; }
        catch (const cv::Exception &e) { tlMessage = e.err; tlFunction = e.func; return e.code == 0 ? 1 : e.code; }
        catch (const std::exception &e) { tlMessage = e.what(); tlFunction.clear(); return 1; }
        catch (...) { tlMessage = "unknown C++ exception"; tlFunction.clear(); return 1; }
    } catch (...) { return 1; }   // out of memory while recording
}
template <class F> inline lcv_status guard(F &&f) noexcept {
    try { f(); return 0; } catch (...) { return record(); }
}
}

const char *lcv_last_error_message(void) noexcept { return tlMessage.c_str(); }
const char *lcv_last_error_function(void) noexcept { return tlFunction.c_str(); }

lcv_status lcv_mat_new(int32_t rows, int32_t cols, int32_t depth, int32_t channels, lcv_mat **out) noexcept {
    return guard([&] { *out = (rows == 0 && cols == 0) ? new lcv_mat() : new lcv_mat(cv::Mat::zeros(rows, cols, CV_MAKETYPE(depth, channels))); });
}
lcv_status lcv_mat_clone(const lcv_mat *m, lcv_mat **out) noexcept { return guard([&] { *out = new lcv_mat(m->m.clone()); }); }
void lcv_mat_free(lcv_mat *m) noexcept { delete m; }
int32_t lcv_mat_rows(const lcv_mat *m) noexcept { return m->m.rows; }
int32_t lcv_mat_cols(const lcv_mat *m) noexcept { return m->m.cols; }
int32_t lcv_mat_depth(const lcv_mat *m) noexcept { return m->m.depth(); }
int32_t lcv_mat_channels(const lcv_mat *m) noexcept { return m->m.channels(); }
size_t lcv_mat_step(const lcv_mat *m) noexcept { return m->m.empty() ? 0 : m->m.step[0]; }
uint8_t *lcv_mat_data(const lcv_mat *m) noexcept { return m->m.data; }
int64_t lcv_live_mats(void) noexcept { return lcv_mat::live; }

int32_t lcv_color_bgr2gray(void) noexcept { return cv::COLOR_BGR2GRAY; }
int32_t lcv_color_gray2bgr(void) noexcept { return cv::COLOR_GRAY2BGR; }
int32_t lcv_color_bgr2rgb(void) noexcept { return cv::COLOR_BGR2RGB; }

lcv_status lcv_cvt_color(const lcv_mat *src, lcv_mat *dst, int32_t code) noexcept { return guard([&] { cv::cvtColor(src->m, dst->m, code); }); }
lcv_status lcv_resize(const lcv_mat *src, lcv_mat *dst, int32_t w, int32_t h, int32_t i) noexcept { return guard([&] { cv::resize(src->m, dst->m, cv::Size(w, h), 0, 0, i); }); }
lcv_status lcv_gaussian_blur(const lcv_mat *src, lcv_mat *dst, int32_t kw, int32_t kh, double sx, double sy) noexcept { return guard([&] { cv::GaussianBlur(src->m, dst->m, cv::Size(kw, kh), sx, sy); }); }
lcv_status lcv_canny(const lcv_mat *src, lcv_mat *dst, double lo, double hi, int32_t ap, int32_t l2) noexcept { return guard([&] { cv::Canny(src->m, dst->m, lo, hi, ap, l2 != 0); }); }
lcv_status lcv_orb(const lcv_mat *img, int32_t n, lcv_keypoint **out, size_t *count, lcv_mat *desc) noexcept {
    return guard([&] {
        std::vector<cv::KeyPoint> k; cv::Mat local;
        cv::ORB::create(n)->detectAndCompute(img->m, cv::noArray(), k, desc ? desc->m : local);
        auto *p = static_cast<lcv_keypoint *>(std::malloc(sizeof(lcv_keypoint) * (k.size() ? k.size() : 1)));
        if (!p) throw std::bad_alloc();
        for (size_t i = 0; i < k.size(); ++i) p[i] = {k[i].pt.x, k[i].pt.y, k[i].size, k[i].angle, k[i].response, k[i].octave};
        *out = p; *count = k.size();
    });
}
