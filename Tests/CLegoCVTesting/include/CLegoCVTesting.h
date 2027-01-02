#ifndef CLEGOCV_TESTING_H
#define CLEGOCV_TESTING_H

#include "CLegoCV.h"
#include "Generated/lcv_generated.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Counts the pixel buffers OpenCV allocates on this thread until `lcvt_stop_tracking`. A buffer is
/// still counted correctly if another thread releases it.
void lcvt_start_tracking(void) LCV_NOEXCEPT;
/// How many were allocated in total.
int64_t lcvt_allocated_buffers(void) LCV_NOEXCEPT;
/// How many of them have not been released.
int64_t lcvt_live_buffers(void) LCV_NOEXCEPT;
void lcvt_stop_tracking(void) LCV_NOEXCEPT;
/// Simulate a failure to allocate OpenCV pixels on the calling thread.
void lcvt_fail_allocations(bool fail) LCV_NOEXCEPT;

typedef enum lcvt_exception : int32_t {
  LCVT_BAD_ALLOC,
  LCVT_RUNTIME_ERROR,
  LCVT_INT,
  LCVT_CV_ERROR,
  LCVT_CV_CODE_ZERO
} lcvt_exception;

/// Throws inside the guard that every C function uses.
lcv_status lcvt_throw(lcvt_exception exception) LCV_NOEXCEPT;

/// Fails during conversion of a list after other outputs have already been allocated.
lcv_status lcvt_partial_results(void) LCV_NOEXCEPT;
/// A nested array must not require fallible copies while Swift is adopting its handles.
lcv_status lcvt_nested_result(void) LCV_NOEXCEPT;
/// An open capture without a device. `retrieve` returns the channel it was asked for as the only pixel.
lcv_status lcvt_channel_capture(lcv_videoio_VideoCapture **out) LCV_NOEXCEPT;

/// OpenCV's name for the type, for example "CV_8UC3". Valid until the next call on this thread.
const char *lcvt_type_name(const lcv_mat *m) LCV_NOEXCEPT;
/// The sum of the first channel, calculated by OpenCV.
double lcvt_sum(const lcv_mat *m) LCV_NOEXCEPT;
/// A second header for the same pixels, as OpenCV functions can return.
lcv_status lcvt_alias(const lcv_mat *m, lcv_mat **out) LCV_NOEXCEPT;
/// Give newHandle a header over the input's pixels with no OpenCV owner.
lcv_status lcvt_unowned(const lcv_mat *m, lcv_mat **out) LCV_NOEXCEPT;
/// Only the middle of the three headers needs a pixel allocation during copyOut.
lcv_status lcvt_mixed_vector(const lcv_mat *m, lcv_mat ***out, size_t *count) LCV_NOEXCEPT;
/// The bits of `cv::bfloat(value)`.
uint16_t lcvt_bfloat_bits(float value) LCV_NOEXCEPT;

// An object that keeps matrices and changes them later, as OpenCV's classes can. Its functions
// follow the conventions of generated code.

typedef struct lcvt_keeper lcvt_keeper;

/// NULL only when memory has run out.
lcvt_keeper *lcvt_keeper_new(void) LCV_NOEXCEPT;
void lcvt_keeper_free(lcvt_keeper *k) LCV_NOEXCEPT;
/// Keeps `m` as its state without copying it, like a property setter or a method that keeps an argument.
lcv_status lcvt_keeper_set_state(lcvt_keeper *k, const lcv_mat *m) LCV_NOEXCEPT;
/// Calls `state.create(rows, cols, CV_8U)`, like a method that sizes its buffers. If the allocation
/// fails, the state has a shape but no pixels.
lcv_status lcvt_keeper_create_state(lcvt_keeper *k, int32_t rows, int32_t cols) LCV_NOEXCEPT;
/// The state, sharing its pixels, like a property getter.
lcv_status lcvt_keeper_state(const lcvt_keeper *k, lcv_mat **out) LCV_NOEXCEPT;
/// Adds 1 to the state and every kept matrix in place and returns the state, sharing its pixels,
/// like `cv::KalmanFilter::predict`.
lcv_status lcvt_keeper_step(lcvt_keeper *k, lcv_mat **out) LCV_NOEXCEPT;
/// Writes the state to `dst`, sharing its pixels.
lcv_status lcvt_keeper_fill(const lcvt_keeper *k, lcv_mat *dst) LCV_NOEXCEPT;
/// Adds 1 to `m` and keeps it.
lcv_status lcvt_keeper_update(lcvt_keeper *k, lcv_mat *m) LCV_NOEXCEPT;
/// Reads `m` without keeping it.
lcv_status lcvt_keeper_sum(const lcvt_keeper *k, const lcv_mat *m, double *out) LCV_NOEXCEPT;
/// Adds 1 to every matrix in place without keeping it, as FaceRecognizerSF.match does to its inputs.
lcv_status lcvt_keeper_change(const lcvt_keeper *k, const lcv_mat *const *items, size_t count) LCV_NOEXCEPT;
/// Keeps every matrix without copying it.
lcv_status lcvt_keeper_set_all(lcvt_keeper *k, const lcv_mat *const *items, size_t count) LCV_NOEXCEPT;
/// The kept matrices, sharing their pixels. `*out` is released with `lcv_free`.
lcv_status lcvt_keeper_all(const lcvt_keeper *k, lcv_mat ***out, size_t *count) LCV_NOEXCEPT;

// `cv::KalmanFilter` with two state variables, position and speed, and one measurement.

typedef struct lcvt_kalman lcvt_kalman;

lcv_status lcvt_kalman_new(lcvt_kalman **out) LCV_NOEXCEPT;
void lcvt_kalman_free(lcvt_kalman *k) LCV_NOEXCEPT;
/// `predict()`, which returns `statePre` and copies it to `statePost`.
lcv_status lcvt_kalman_predict(lcvt_kalman *k, lcv_mat **out) LCV_NOEXCEPT;
/// Sets the property `statePost`.
lcv_status lcvt_kalman_set_state_post(lcvt_kalman *k, const lcv_mat *m) LCV_NOEXCEPT;
/// Gets the property `statePost`.
lcv_status lcvt_kalman_state_post(const lcvt_kalman *k, lcv_mat **out) LCV_NOEXCEPT;

/// Saves a `cv::flann::Index` of the rows. Swift can only load one.
lcv_status lcvt_save_search_index(const lcv_mat *features, const char *path) LCV_NOEXCEPT;
/// Writes an LSH index using OpenCV's native file format on this platform.
lcv_status lcvt_save_lsh_index(const lcv_mat *features, const char *path, int32_t key_bits) LCV_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#endif
