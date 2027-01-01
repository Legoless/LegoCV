#ifndef CLEGOCV_H
#define CLEGOCV_H

// The C interface between OpenCV and the Swift layer. Private to LegoCV.
//
// Conventions, also followed by generated headers:
// - Names start with `lcv_`. Functions that can fail return `lcv_status`.
// - Results are written through pointers, and only on success.
// - No C++ exception leaves a function.
// - Arrays returned by a function are released with `lcv_free`. An array of `lcv_mat *` hands the
//   matrices over to the caller.
// - A matrix used as output is overwritten. The caller prepares it with `lcv_mat_begin_output`.
// - The Swift layer applies the rules for matrices that OpenCV objects keep, see `Mat.swift`.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define LCV_NOEXCEPT noexcept
extern "C" {
#else
#define LCV_NOEXCEPT
#endif

// MARK: Errors

/// 0 on success, otherwise OpenCV's error code, or `LCV_STATUS_CXX_EXCEPTION`.
/// `lcv_last_error_*` has the details until the next failure on the same thread.
typedef int32_t lcv_status;

/// A C++ exception that did not come from OpenCV. OpenCV's own codes are negative.
#define LCV_STATUS_CXX_EXCEPTION 1

const char *lcv_last_error_name(void) LCV_NOEXCEPT;
const char *lcv_last_error_message(void) LCV_NOEXCEPT;
const char *lcv_last_error_function(void) LCV_NOEXCEPT;

/// Always fails: reports that `value` does not fit in OpenCV's 32-bit `int`.
lcv_status lcv_fail_int32(int64_t value) LCV_NOEXCEPT;

/// Releases an array returned by another function. NULL is allowed.
void lcv_free(void *pointer) LCV_NOEXCEPT;

/// Handles and arrays created minus those released on this thread. The memory tests use it.
int64_t lcv_balance(void) LCV_NOEXCEPT;

// MARK: Element types

/// LegoCV's own numbers. OpenCV's codes changed in 5.x, so only the C++ side knows them.
typedef enum lcv_depth : int32_t {
  LCV_DEPTH_UINT8,
  LCV_DEPTH_INT8,
  LCV_DEPTH_UINT16,
  LCV_DEPTH_INT16,
  LCV_DEPTH_UINT32,
  LCV_DEPTH_INT32,
  LCV_DEPTH_UINT64,
  LCV_DEPTH_INT64,
  LCV_DEPTH_FLOAT16,
  LCV_DEPTH_BFLOAT16,
  LCV_DEPTH_FLOAT32,
  LCV_DEPTH_FLOAT64,
  LCV_DEPTH_BOOL,
  LCV_DEPTH_FLOAT8_E4M3FN,
  LCV_DEPTH_FLOAT8_E4M3FNUZ
} lcv_depth;

/// Size of one channel of one element in bytes.
size_t lcv_depth_size(lcv_depth depth) LCV_NOEXCEPT;

// MARK: Mat

/// Owns one `cv::Mat` header. Several headers can share pixels, which OpenCV counts.
typedef struct lcv_mat lcv_mat;

/// An empty matrix. Returns NULL only when memory has run out.
lcv_mat *lcv_mat_new_empty(void) LCV_NOEXCEPT;
/// Copies `count` tightly packed elements of `element_size` bytes, or fills the matrix with zeros
/// if `element_size` is 0.
lcv_status lcv_mat_new(const ptrdiff_t *shape, size_t dims, lcv_depth depth, int32_t channels,
                       const void *elements, size_t count, size_t element_size, lcv_mat **out) LCV_NOEXCEPT;
/// Uses outside memory without copying it. LegoCV never writes to it. `release(context)` runs
/// when the last header that shares the memory is gone, on any thread. Not called on failure.
lcv_status lcv_mat_new_wrapping(const void *data, size_t byte_count, ptrdiff_t rows, ptrdiff_t cols,
                                lcv_depth depth, int32_t channels, ptrdiff_t bytes_per_row,
                                void *context, void (*release)(void *context), lcv_mat **out) LCV_NOEXCEPT;
/// A tightly packed copy.
lcv_status lcv_mat_clone(const lcv_mat *m, lcv_mat **out) LCV_NOEXCEPT;
/// Shares pixels with `m`. Operations treat the region as a whole image: they never look at
/// pixels outside it, unlike on a `cv::Mat` made with a `cv::Rect`.
lcv_status lcv_mat_region(const lcv_mat *m, const ptrdiff_t *starts, const ptrdiff_t *ends, size_t dims,
                          lcv_mat **out) LCV_NOEXCEPT;
/// Shares pixels with `m`, or copies them first if rows are padded.
lcv_status lcv_mat_reshape(const lcv_mat *m, const ptrdiff_t *shape, size_t dims, int32_t channels,
                           lcv_mat **out) LCV_NOEXCEPT;
void lcv_mat_free(lcv_mat *m) LCV_NOEXCEPT;

/// Whether the pixels may be written: no other header shares them and they are not outside memory.
bool lcv_mat_is_exclusive(const lcv_mat *m) LCV_NOEXCEPT;
/// Replaces the pixels with a copy unless they are exclusive already.
lcv_status lcv_mat_make_exclusive(lcv_mat *m) LCV_NOEXCEPT;
/// How many headers share the pixels, 0 if nothing owns them. A nonempty copy passed to an
/// object for a retention check starts with one owner.
size_t lcv_mat_share_count(const lcv_mat *m) LCV_NOEXCEPT;

/// Prepares `m` to receive a result. OpenCV then sees an empty matrix, so the result has the same
/// shape, type and values as in a new matrix. A destination of at least two dimensions can reuse
/// its entire, unshared allocation for the same byte count. End each output on the same thread.
lcv_status lcv_mat_begin_output(lcv_mat *m) LCV_NOEXCEPT;
/// Releases the memory that no result reused. Call it even if the operation failed.
void lcv_mat_end_output(lcv_mat *m) LCV_NOEXCEPT;

/// Prepares `m` for a function that can leave elements of its result unchanged, for example outside
/// a mask. OpenCV sees the pixels of `m`. If it allocates others, they start as zeros.
void lcv_mat_begin_update(lcv_mat *m) LCV_NOEXCEPT;
/// Call it even if the operation failed.
void lcv_mat_end_update(lcv_mat *m) LCV_NOEXCEPT;

/// -1 if there are more than two dimensions.
int32_t lcv_mat_rows(const lcv_mat *m) LCV_NOEXCEPT;
int32_t lcv_mat_cols(const lcv_mat *m) LCV_NOEXCEPT;
size_t lcv_mat_dims(const lcv_mat *m) LCV_NOEXCEPT;
ptrdiff_t lcv_mat_size(const lcv_mat *m, size_t dim) LCV_NOEXCEPT;
/// Distance in bytes between neighbours along a dimension.
ptrdiff_t lcv_mat_stride(const lcv_mat *m, size_t dim) LCV_NOEXCEPT;
ptrdiff_t lcv_mat_bytes_per_row(const lcv_mat *m) LCV_NOEXCEPT;
lcv_depth lcv_mat_depth(const lcv_mat *m) LCV_NOEXCEPT;
int32_t lcv_mat_channels(const lcv_mat *m) LCV_NOEXCEPT;
/// Number of values, counting every channel.
size_t lcv_mat_element_count(const lcv_mat *m) LCV_NOEXCEPT;
/// NULL if the matrix is empty.
void *lcv_mat_data(const lcv_mat *m) LCV_NOEXCEPT;
/// From the first to the last byte in use, with the padding in between but none at the end.
size_t lcv_mat_byte_count(const lcv_mat *m) LCV_NOEXCEPT;

/// Checks the element type and every index, then returns the address of one value.
lcv_status lcv_mat_element(const lcv_mat *m, const ptrdiff_t *indices, size_t count, int32_t channel,
                           lcv_depth depth, size_t element_size, void **out) LCV_NOEXCEPT;
/// A row is the run along the last dimension. `indices` selects it in all the others.
lcv_status lcv_mat_row(const lcv_mat *m, const ptrdiff_t *indices, size_t count, lcv_depth depth,
                       size_t element_size, void **out, size_t *element_count) LCV_NOEXCEPT;
/// Copies all values to `out`, tightly packed.
lcv_status lcv_mat_copy_elements(const lcv_mat *m, lcv_depth depth, size_t element_size, void *out,
                                 size_t count) LCV_NOEXCEPT;

// MARK: Operations

typedef struct lcv_keypoint {
  float x, y, size, angle, response;
  int32_t octave, class_id;
} lcv_keypoint;

typedef enum lcv_color_conversion : int32_t {
  LCV_COLOR_BGR_TO_GRAY,
  LCV_COLOR_GRAY_TO_BGR,
  LCV_COLOR_BGR_TO_RGB
} lcv_color_conversion;

typedef enum lcv_interpolation : int32_t {
  LCV_INTERPOLATION_NEAREST,
  LCV_INTERPOLATION_LINEAR,
  LCV_INTERPOLATION_CUBIC,
  LCV_INTERPOLATION_AREA
} lcv_interpolation;

lcv_status lcv_cvt_color(const lcv_mat *src, lcv_mat *dst, lcv_color_conversion conversion) LCV_NOEXCEPT;
lcv_status lcv_resize(const lcv_mat *src, lcv_mat *dst, int32_t width, int32_t height,
                      lcv_interpolation interpolation) LCV_NOEXCEPT;
lcv_status lcv_gaussian_blur(const lcv_mat *src, lcv_mat *dst, int32_t kernel_width, int32_t kernel_height,
                             double sigma_x, double sigma_y) LCV_NOEXCEPT;
lcv_status lcv_canny(const lcv_mat *src, lcv_mat *dst, double low, double high, int32_t aperture,
                     bool l2_gradient) LCV_NOEXCEPT;
/// `*keypoints` is released with `lcv_free`.
lcv_status lcv_orb(const lcv_mat *image, int32_t max_features, lcv_keypoint **keypoints, size_t *count,
                   lcv_mat *descriptors) LCV_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#endif
