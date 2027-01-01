# OpenCV 5.1 media tests

The [C++ references](ReferenceFixtures/Generated/Media.hpp) use generated pixels and temporary
files. The [Swift tests](LegoCVTests/Generated) run against the same OpenCV release.
See [Tests](README.md) for regeneration and [binding coverage](../Scripts/generate/Coverage.md)
for omissions and their reasons.

## Image files

The builds include JPEG, PNG, WebP, TIFF, GIF, BMP, Sun raster, PXM (PBM, PGM, PPM and PNM),
PAM, PFM and Radiance HDR. The suite compares the encoded bytes and decoded pixels and
checks multipage TIFF, GIF, animated PNG, animated WebP and PNG metadata.

`CV.imread(path, dst: &pixels)` passes an existing allocation to OpenCV, which checks
its size, type and continuity. `CV.imread(path, into: &pixels)` replaces the destination
with the result of the returning overload and can change shape or type.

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

For an unavailable backend, capture and writer constructors return closed objects.
`open`, `read`, `grab`, `retrieve` and `write` return false. A failed read returns an empty
matrix. Unsupported properties return -1. Asking a closed object for its backend name
throws `CVError`, as does a failed capture open with exception mode enabled.
`VideoCapture.waitAny` requires open streams from one V4L2 backend. Closed streams,
mixed backends and ordinary video files throw `CVError`.

The four untested Swift calls would open a physical camera and require device access
and permission. No test requests either.

- `VideoCapture.init(index:apiPreference:)`
- `VideoCapture.init(index:apiPreference:params:)`
- `VideoCapture.open(_:apiPreference:)` with an integer index
- `VideoCapture.open(_:apiPreference:params:)` with an integer index

Device enumeration uses a file-only backend. Live device discovery and a successful
V4L2 wait require hardware and remain unverified.
