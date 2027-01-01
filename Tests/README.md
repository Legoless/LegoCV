# Tests

```sh
Scripts/test.sh                   # client checks, debug, release, AddressSanitizer and ThreadSanitizer
Scripts/test.sh debug             # client checks and one test configuration
Tests/check-mat-element.sh        # only type-check the client and reject invalid MatElement conformances
Tests/check-client.sh       # what code outside the package can and cannot write
swift run ReferenceFixtures Tests/LegoCVTests/Fixtures   # regenerate every expected result
```

The OpenCV library has to be in `Artifacts/`, see `Scripts/`: `COpenCV.xcframework` on Apple
platforms and `COpenCV.artifactbundle` on Linux, where `swift test` runs in the official `swift`
image. For iOS and visionOS use `xcodebuild -scheme LegoCV-Package` with a simulator destination.

See [Core and image processing](CoreAndImgproc.md) for contour and corner pipelines, mutable regions,
file storage and partial outputs. [Media](Media.md) covers codecs, photography, stitching and video.

## Expected results

`ReferenceFixtures` is a C++ program that uses only OpenCV, not LegoCV. It writes the files in
`LegoCVTests/Fixtures`, which are committed. To cover another function:

1. Call it in `ReferenceFixtures`, in the file of its module, and end with `f.write("module/name", result)`.
2. Regenerate the files. Existing ones should not change; `git status` shows if they do.
3. In Swift, call `try expect(result, matches: "module/name")`.

A comparison is exact unless it gets a `Tolerance`. Use one only if results can differ between CPUs,
and say why in a comment.

## Memory

`expectNoLeaks { … }` fails if the code in it does not release every handle, array and pixel buffer.
C++ helpers for the tests are in `CLegoCVTesting`.

## OpenCV objects

Give every suite the trait `.checksKeptArguments`. Methods, constructors and factories can keep
matrices. In tests, each `keeping: .no` argument gets a fresh copy, including each matrix in a
vector. More than one owner after the call fails the test, even when the object already held the
original. Put `withArgumentHandle` outside `withOutputHandle` so outputs detach before the check.
For intentional retention, choose `keeping: .reading` or `.writing`. The rules are next to the helpers in
`Sources/LegoCV/Mat.swift`. `KeptMatrixTests` checks them with a small C++ object, `lcvt_keeper`, and
with `cv::KalmanFilter`.
