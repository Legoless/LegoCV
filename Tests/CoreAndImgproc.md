# OpenCV 5.1 core and image processing

The [client program](Clients/Contours.swift) imports just LegoCV. It draws a rectangle,
measures the contour, refines the detected corners and back-projects a two-bin
histogram. [The client check](check-client.sh) compiles the program in Swift 6 mode.
Its output is

```text
240.0 64.0 21 13
4
[1263.0, 273.0] 126.0
```

The foreground covers 21 × 13 pixels. The contour follows the centers of the outer
pixels, so its sides measure 20 and 12. Its area is 240 and its perimeter is 64.

## Moving data between calls

| Result | Next call |
|---|---|
| A contour from `findContours` or `findContoursLinkRuns` | Pass the `[Point]` directly to `arcLength`, `contourArea`, `boundingRect`, `moments`, the polygon and hull operations, or a shape fit. |
| A `[Point2f]` from `RotatedRect.points()` | Pass the points to the shape operations without rounding the coordinates. |
| A matrix from `goodFeaturesToTrack` | Check `corners.isEmpty` first. If points were found, pass `corners: &corners` to `cornerSubPix`. The inout `[Point2f]` form still works. |
| A hull from `convexHull` | Pass the matrix to `fillConvexPoly`. For `convexityDefects`, request indices with `returnPoints: false`. |
| A histogram from `calcHist` | Pass it to `compareHist` or `calcBackProject`. Channel indices count across the input images in order. |
| A matrix's `shape` | Pass the `[Int]` to `broadcast`. An empty shape represents a scalar. All dimensions must be nonnegative. An Int32 matrix also works, including a column with padded rows. |

OpenCV limits some operations to one coordinate type. Defects take integer points.
The minimum enclosing convex polygon and the affine and perspective map fits take
`Point2f`. Paired point arrays use the same element type. The original matrix
overloads remain available. Give an empty point array an explicit element type.

## Writing part of an image

`region(rows:cols:)` returns a value with copy-on-write pixels. To update the
original image, use a mutable region.

```swift
var image = try Mat(rows: 18, cols: 32)
let patch = try Mat(rows: 4, cols: 6, elements: (0..<24).map(UInt8.init))
try image.withMutableRegion(rows: 3..<7, cols: 10..<16) { region in
  try CV.flip(patch, flipCode: 1, into: &region)
}
```

The closure starts with the existing pixels. After it returns, the result must
match the region's size, depth and channel count. A mismatch throws `OpenCVError`.
If the closure throws, no pixels are written back. An image or region retained
outside the closure keeps its own value. The [region tests](LegoCVTests/MutableRegionTests.swift)
compare masked, replaced and overlapping rectangles with [C++](ReferenceFixtures/Regions.cpp).

## Outputs and initial values

| Operation | Behavior |
|---|---|
| Masked copy, add, subtract, bitwise operations and normalization | The `into:` form preserves unselected pixels in a matching destination. A fresh or resized destination starts at zero. |
| Affine, perspective, polar and remap operations | A transparent border preserves pixels outside the source. |
| Threshold with `.dryrun` | Returns the level and preserves the pixels and strides of an existing destination. The returning form has an empty image. |
| `thresholdWithMask` | Supply a destination matching the input and a single-channel byte or Boolean mask of the same size. Unselected pixels keep their values, including at the limits of `UInt8`, `UInt16` and `Int16`. |
| `calcHist` and `batchDistance` | `accumulate` reads previous bins. A nonzero `update` with positive `K` reads the earlier distances and indices. |
| `kmeans` | `.useInitialLabels` requires a continuous Int32 label vector with one element per sample. OpenCV otherwise creates a new buffer before reading the guess. |
| `calcCovarMatrix` and PCA | `.useAvg` uses the supplied covariance mean. PCA uses a nonempty mean and computes one when given an empty matrix. |
| `dft`, `solve` and `solveCubic` | Unwritten entries start at zero. Check the returned status or root count before using them. |
| `initInverseRectificationMap` | Unwritten fixed-point map fractions start at zero. |

The tests check masks, shared values, fresh outputs, swapped destination order,
invalid sizes and partial writes. See [output rules](LegoCVTests/Generated/RuleTests.swift),
[flags](LegoCVTests/Generated/OutputFlagTests.swift) and
[image statistics](LegoCVTests/Generated/ImageStatisticsTests.swift).

OpenCV 5.1.0 can fill or copy an entire integer image when the threshold falls
below the minimum or reaches the maximum. For these cases the bridge puts the
result in a temporary matrix and copies only the selected pixels. The
[C++ reference](ReferenceFixtures/Generated/OutputFlags.cpp) computes the
expected result with an unmasked threshold and a separate masked copy.

## Files and borrowed nodes

`FileStorage` chooses the format from the filename or format flags. For a memory
writer, the filename selects the format. For a memory reader, pass the document
itself. The [storage tests](LegoCVTests/Generated/StorageTests.swift) compare both
the encoded bytes and the decoded fields of YAML, JSON and XML documents, on
disk and in memory. Boolean spelling depends on the format.

A node keeps its storage alive. Explicitly releasing or reopening the storage
invalidates older nodes, including nested nodes. Read nodes from a reader and
write values, comments and structures to a writer. A rejected
`releaseAndGetString()` on a reader leaves its nodes usable. A missing key
returns an empty node. Check `empty()` before reading a value. A nameless node,
including a sequence element, returns an empty string from `name()`. Swift checks
`isNamed()` first because OpenCV 5.1.0 can mistake the value for a key offset.

`root(streamidx:)` takes a zero-based stream index and throws `OpenCVError`
outside the available streams. Read numeric values with `real()` and text with
`string()`. Both throw `OpenCVError` on a node of the wrong type. File storage
rejects an embedded zero character in a filename, document, key or string value
before OpenCV can truncate it. A rejected filename leaves the current reader open.

## Reference comparisons

[ReferenceFixtures](ReferenceFixtures/Generated/Bindings.cpp) calls OpenCV
directly. The inputs come from code, including the drawings, lens parameters
and partially occluded targets used to distinguish Hough votes. The
[Swift tests](LegoCVTests/Generated) check shapes, element types, channels and
values. Comparisons are exact unless a comment gives the tolerance and its
reason. For clocks the stable quantities are the tick and unit relationships.
For hardware and file paths the tests compare observable properties without
storing a machine's build log or filesystem paths. The supplied builds disable
OpenCL and IPP. The device tests compare the native error from each unavailable
query.

Run the commands in [Tests](README.md) to regenerate the references. Then run
`Scripts/untested.py core imgproc geometry` to check execution of every generated
public Swift function and initializer, including overloads. A returning function
can call its own `into:` form. Execution coverage alone cannot check the result.

## Exclusions

[Header coverage](../Scripts/generate/Coverage.md) names each declaration and
its reason. A [generator test](../Scripts/generate/tests/test_core_imgproc.py)
checks the reviewed headers when the OpenCV pin changes.

| Core header | Excluded | Reason |
|---|---:|---|
| `cuda.hpp` | 183 | CUDA is disabled. |
| `bindings_utils.hpp` | 44 | 39 functions and three types are test-only. Two declarations exercise Python keywords. |
| `mat.hpp` | 11 | Native allocation, mapping, argument passing, matrix layout flags and fixed shape capacity. |
| `opengl.hpp` | 10 | OpenGL interoperation is disabled. |
| `ocl.hpp` | 3 | Two kernel settings and an execution context without wrapped methods. |
| `utils/instrumentation.hpp` | 3 | Optional trace instrumentation is disabled. |
| `quaternion.hpp` | 2 | Settings for an unwrapped C++ template. |
| `core.hpp` | 2 | RNG modes and C++ parameter type tags. |
| `check.hpp` | 1 | OpenCV's internal comparison diagnostics. |
| **Total** | **259** | **No missing core or imgproc declarations.** |
