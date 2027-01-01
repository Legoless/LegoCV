#ifndef CLEGOCV_H
#define CLEGOCV_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#define LCV_NOEXCEPT noexcept
#else
#define LCV_NOEXCEPT
#endif

/// Opaque handle owning one cv::Mat header (the pixels are reference counted by OpenCV).
typedef struct lcv_mat lcv_mat;
typedef struct { float x, y, size, angle, response; int32_t octave; } lcv_keypoint;

/// Every function returns 0 on success, otherwise an OpenCV error code (negative)
/// or 1 for a non-OpenCV C++ exception. Details: lcv_last_error_* on the same thread.
typedef int32_t lcv_status;
const char *lcv_last_error_message(void) LCV_NOEXCEPT;
const char *lcv_last_error_function(void) LCV_NOEXCEPT;

lcv_status lcv_mat_new(int32_t rows, int32_t cols, int32_t depth, int32_t channels, lcv_mat **out) LCV_NOEXCEPT;
lcv_status lcv_mat_clone(const lcv_mat *m, lcv_mat **out) LCV_NOEXCEPT;
void lcv_mat_free(lcv_mat *m) LCV_NOEXCEPT;
int32_t lcv_mat_rows(const lcv_mat *m) LCV_NOEXCEPT;
int32_t lcv_mat_cols(const lcv_mat *m) LCV_NOEXCEPT;
int32_t lcv_mat_depth(const lcv_mat *m) LCV_NOEXCEPT;
int32_t lcv_mat_channels(const lcv_mat *m) LCV_NOEXCEPT;
size_t lcv_mat_step(const lcv_mat *m) LCV_NOEXCEPT;
uint8_t *lcv_mat_data(const lcv_mat *m) LCV_NOEXCEPT;
int64_t lcv_live_mats(void) LCV_NOEXCEPT;

int32_t lcv_color_bgr2gray(void) LCV_NOEXCEPT;
int32_t lcv_color_gray2bgr(void) LCV_NOEXCEPT;
int32_t lcv_color_bgr2rgb(void) LCV_NOEXCEPT;

lcv_status lcv_cvt_color(const lcv_mat *src, lcv_mat *dst, int32_t code) LCV_NOEXCEPT;
lcv_status lcv_resize(const lcv_mat *src, lcv_mat *dst, int32_t w, int32_t h, int32_t interpolation) LCV_NOEXCEPT;
lcv_status lcv_gaussian_blur(const lcv_mat *src, lcv_mat *dst, int32_t kw, int32_t kh, double sx, double sy) LCV_NOEXCEPT;
lcv_status lcv_canny(const lcv_mat *src, lcv_mat *dst, double lo, double hi, int32_t aperture, int32_t l2) LCV_NOEXCEPT;
/// `descriptors` may be NULL. `*keypoints` is malloc'ed; release it with free().
lcv_status lcv_orb(const lcv_mat *img, int32_t nfeatures, lcv_keypoint **keypoints, size_t *count, lcv_mat *descriptors) LCV_NOEXCEPT;
#ifdef __cplusplus
}
#endif
#endif
