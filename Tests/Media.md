# OpenCV 5.1 media tests

The [C++ references](ReferenceFixtures/Generated/Media.hpp) use generated pixels and temporary
files. The [Swift tests](LegoCVTests/Generated) run against the same OpenCV release.
See [Tests](README.md) for regeneration and [binding coverage](../Scripts/generate/Coverage.md)
for omissions and their reasons. The [Swift migration list](MediaAPI.md) covers renamed
members, option sets and optional masks.

## Image files

The builds include JPEG, PNG, WebP, TIFF, GIF, BMP, Sun raster, PXM (PBM, PGM, PPM and PNM),
PAM, PFM and Radiance HDR. The suite compares the encoded bytes and decoded pixels and
checks multipage TIFF, GIF, animated PNG, animated WebP and PNG metadata.
All four decoders accept the `[UInt8]` buffer from an encoder or a `Mat`.
Multipage GIF, PNG and WebP files use the animation encoders. Supply frames of the
same size and type. TIFF pages can have different dimensions.

Sun raster files (`.ras` and `.sr`) have even-length rows. LegoCV supplies a zero
padding byte for odd-length rows, including regions of larger images. PAM regions
are packed before encoding. The tests compare the encoded bytes with C++ for both still images and video sequences.

For animated PNG with a fallback image, use grayscale or BGRA frames and a
`stillImage` of the same size and type. BGR frames work without a fallback.
The Swift input stays unchanged when the encoder writes a file or a buffer.
To read a slice of an animated PNG, the page reader composes preceding frames
before discarding them. It expands grayscale frames to color after composition,
so each new frame sees the correct background.

`CV.imread(path, dst: &pixels)` passes an existing allocation to OpenCV, which checks
its size, type and continuity. In the 5.1.0 PNG reader, a missing file or broken
header leaves existing pixels intact. A failure while decoding the pixels clears
the matrix. `CV.imread(path, into: &pixels)` replaces the destination with the
result of the returning overload and can change shape or type.

## Photo

The suite covers filtering, mask-based edits, alignment, calibration, tone mapping,
color correction and contour extraction. OpenCV erodes some single-channel editing
masks in place. The Swift calls give it a copy, so repeated edits see the same mask.

Use a single-channel `Float` matrix with one time per image for calibration and
exposure merging. Rows, columns and strided column views give the same result.
Mertens fusion ignores exposure times. Denoising can reflect the border to handle
a template wider than the image when the accumulated distances fit in an `Int32`.
A spatial scale of zero is valid for recursive edge filtering. Use a positive
scale for normalized convolution.

OpenCV 5.1.0 uses shared color-space caches even for separate correction models.
Calls to `CV.ccm.ColorCorrectionModel` run under a single lock to protect those
caches. The concurrency test fits eight independent models and compares each fit.
Use three-channel `Double` samples and reference colors, a one-channel `UInt8`
patch mask and one `Double` weight per sample. In OpenCV 5.1.0,
`correctImage(_:isLinear:)` overwrites the intermediate linear result with the
final corrected image even when `isLinear` is true. The C++ reference and Swift
test exercise both settings on the same model.

## Video backends

| Build | File reader and writer | Native capture | File round trips in the suite |
|---|---|---|---|
| macOS | AVFoundation, CV_IMAGES, CV_MJPEG | AVFoundation | QuickTime JPEG, MJPEG AVI, PNG sequence |
| iOS | AVFoundation, CV_IMAGES, CV_MJPEG | AVFoundation | MJPEG AVI, PNG sequence |
| visionOS | AVFoundation, CV_IMAGES, CV_MJPEG | Camera creation is disabled in OpenCV | MJPEG AVI, PNG sequence |
| Linux arm64 and x86_64 | CV_IMAGES, CV_MJPEG | V4L2 | MJPEG AVI, PNG sequence |

Use `CV.videoio_registry.hasBackend(_:)` to check availability. Desktop registries can
list plugin slots without an installed plugin. Neither FFmpeg nor GStreamer ships in these
builds. Linux also registers V4L2 for device paths. It has no V4L2 writer. Mobile
AVFoundation finalizes files asynchronously, so the file round trips there select
OpenCV's synchronous backends explicitly.

AVFoundation and CV_MJPEG require unsigned 8-bit frames. The CV_IMAGES sequence
test also verifies 16-bit PNG. The single-channel MJPEG test uses midrange grays.
OpenCV 5.1.0's built-in encoder amplifies contrast on this path and can clip or
reject high-contrast blocks differently on arm64 and x86_64.

For an unavailable backend, capture and writer constructors return closed objects.
`open`, `read`, `grab`, `retrieve` and `write` return false. A failed read returns an empty
matrix. Unsupported properties return -1. Asking a closed object for its backend name
throws `OpenCVError`, as does a failed capture open with exception mode enabled.
`VideoCapture.waitAny` requires open streams from one V4L2 backend. Closed streams,
mixed backends and ordinary video files throw `OpenCVError`.

The four index-based `VideoCapture` initializers and `open` methods are exercised with
the file-only `.images` backend. Both programs check that this backend has no camera
handler before passing an index. They compare closed captures, failed opens and errors
for exception mode and invalid parameters. Device enumeration also uses this backend.
Live camera capture, device discovery and a successful V4L2 wait require hardware and
remain unverified. No test requests camera permission.

The backends in these builds ignore the channel passed to `retrieve(flag:)`. The test
uses a small C++ capture that returns the channel as its pixel. Seeking before the first
frame throws for Motion JPEG. Image sequences still clamp the same seek to zero.
The MJPEG writer accepts changes to the stripe setting until a frame is written.
The effective stripe count can then stay the same or increase. Reopening the writer
resets the count.

## Stitching and tracking

The panorama tests use two 128 × 112 crops of a generated 168 × 112 picture. They
compare all pixels after direct stitching, composition from an estimated transform
and composition with replacement images. Estimation supplies the seam images for
one call to `composePanorama()`. Pass images again or estimate another transform
before composing a second time.

After estimating a transform, call `component()` to see which images matched.
`composePanorama()` works with any retained set. To supply replacements, pass
one image of the original size for each retained index. For `[0, 1]` of three,
pass two images. For `[1, 2]` of three, the replacement overload throws because
the retained indices must start at zero and have no gaps. Estimate again with
just the two matching images to use replacements. A rejected list leaves the
estimate usable.

Call `Timelapser.initialize(_:sizes:)` before `process`. Each initialization
starts with a black frame, even when the size stays the same.

`resultRoi`, `resultTl` and `resultRoiIntersection` require at least one image.
An intersection can be empty when the images touch. A gap throws an error.
The crop timelapser needs a nonempty intersection.

The binary descriptor tests exercise widths from 2 to 61 bytes, including
AKAZE descriptors. Padding a descriptor with zeros preserves Hamming distances.
An image without features has no matches. Stitching and ORB feature detection
require 8-bit images.

`CV.detail.SphericalProjector(scale:K:R:)` sets the scale and camera matrices together.
Choose a projection and a scale with `PyRotationWarper(type: "plane", scale: 9.5)`.
The empty constructor throws because OpenCV leaves the implementation pointer null.
OpenCV 5.1.0 implements `getScale()` as a constant 1 and ignores `setScale`. The tests
compare that behavior with the C++ wrapper.

`Tracker.initialize(_:boundingBox:)` is OpenCV's `Tracker::init`. Initialize before
updating and call `getTrackingScore()` after the first update. MIL uses a single
candidate window to keep the result independent of random feature selection.
[Small ONNX graphs](ReferenceFixtures/Generated/MediaNetworks.hpp) exercise LightGlue
match filtering and Vit predictions on both sides of a confidence threshold. Nano
uses separate feature and prediction graphs. DaSiamRPN uses different kernel shapes
for classification and regression, so swapping them would fail. Each tracker checks
bounding boxes and scores. These tests do not assess the accuracy of trained networks.

## Reproducing the comparisons

The checked-in fixtures are from the Apple arm64 build. Regenerate twice on the same
host to check byte stability. The Swift tests compare against these files on every
platform. Their tolerance comments identify differences such as SVD rounding and
Float interpolation. The only files used at runtime are bundled fixtures and files
created inside each test's temporary directory.
