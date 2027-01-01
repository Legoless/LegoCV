#ifndef CLEGOCV_TESTING_H
#define CLEGOCV_TESTING_H

#include "CLegoCV.h"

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

/// OpenCV's name for the type, for example "CV_8UC3". Valid until the next call on this thread.
const char *lcvt_type_name(const lcv_mat *m) LCV_NOEXCEPT;
/// The sum of the first channel, calculated by OpenCV.
double lcvt_sum(const lcv_mat *m) LCV_NOEXCEPT;
/// A second header for the same pixels, as OpenCV functions can return.
lcv_status lcvt_alias(const lcv_mat *m, lcv_mat **out) LCV_NOEXCEPT;
/// The bits of `cv::bfloat(value)`.
uint16_t lcvt_bfloat_bits(float value) LCV_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#endif
