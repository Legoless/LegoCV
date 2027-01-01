// What the generated C functions have in common.
//
// Every generated function returns an lcv_status (see CLegoCV.h) and follows these rules:
// - A list or a string is an lcv_array. As an input it is borrowed for the call. As an output
//   it is allocated here, and so is everything inside it: release each level with lcv_free().
// - A `lcv_mat *` output is an existing handle that the function fills. Inside an lcv_array or a
//   struct it is a new handle: release it with lcv_mat_free().
// - An object handle that comes back is new: release it with the matching `_free` function.
// - A pointer to an input is NULL when the caller wants OpenCV's default value.
#ifndef LCV_RUNTIME_H
#define LCV_RUNTIME_H
#include <stdbool.h>
#include "../CLegoCV.h"
#ifdef __cplusplus
extern "C" {
#endif

/// A list of `count` elements. Strings are lists of UTF-8 bytes without a terminator.
typedef struct { void *data; size_t count; } lcv_array;

/// cv::MatShape. `dims` is -1 for an empty shape and 0 for a scalar.
typedef struct { int32_t dims, layout, C; int32_t size[10]; } lcv_core_MatShape;

void lcv_free(void *memory) LCV_NOEXCEPT;

/// CV_MAKETYPE, for example CV_32FC2 from the depth of `float` and two channels.
lcv_status lcv_make_type(int32_t depth, int32_t channels, int32_t *type) LCV_NOEXCEPT;

/// The number of OpenCV objects that are alive behind handles. Tests use it to find leaks.
int64_t lcv_live_objects(void) LCV_NOEXCEPT;
/// Whether something besides this handle refers to the pixels, for example an OpenCV object
/// that kept its input. Writing to such a matrix would change what the other one sees.
bool lcv_mat_is_shared(const lcv_mat *m) LCV_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#endif
