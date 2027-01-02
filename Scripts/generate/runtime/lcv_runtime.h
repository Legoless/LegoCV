// What the generated C functions have in common, next to the conventions in CLegoCV.h:
//
// - A list or a string is an lcv_array. As an input it is borrowed for the call. As an output it
//   and everything inside it is new: release each level with lcv_free().
// - A matrix inside a list or a struct is a handle. As an output it is new: release it with
//   lcv_mat_free().
// - An object is a handle too, with the type of its topmost base class. One that comes back is
//   new: release it with the `_free` function of that class.
// - A pointer to an input is NULL when the caller wants OpenCV's default value.
#ifndef LCV_RUNTIME_H
#define LCV_RUNTIME_H

#include "../CLegoCV.h"

#ifdef __cplusplus
extern "C" {
#endif

/// A list of `count` elements. A string is a list of UTF-8 bytes without a terminator.
typedef struct lcv_array {
  void *data;
  size_t count;
} lcv_array;

/// The type of a matrix element, for example 32-bit floats with two channels.
typedef struct lcv_type {
  lcv_depth depth;
  int32_t channels;
} lcv_type;

/// `cv::MatShape`. `dims` is -1 for an empty shape and 0 for a scalar.
typedef struct lcv_core_MatShape {
  int32_t dims, layout, C;
  int32_t size[10];
} lcv_core_MatShape;

/// Conversion failures use the same error reporting as OpenCV calls.
lcv_status lcv_fail_dimensions(size_t count) LCV_NOEXCEPT;
lcv_status lcv_fail_size(int64_t value) LCV_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#endif
