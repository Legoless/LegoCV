# Tests

```sh
Scripts/test.sh                   # debug, release, AddressSanitizer and ThreadSanitizer
Scripts/test.sh debug             # one of them
Tests/check-mat-element.sh        # type-check a client and reject invalid MatElement conformances
Tests/check-initializers.sh       # a subclass must not offer the initializers of its base class
swift run ReferenceFixtures Tests/LegoCVTests/Fixtures   # regenerate every expected result
```

The OpenCV library has to be in `Artifacts/`, see `Scripts/`: `COpenCV.xcframework` on Apple
platforms and `COpenCV.artifactbundle` on Linux, where `swift test` runs in the official `swift`
image. For iOS and visionOS use `xcodebuild -scheme LegoCV-Package` with a simulator destination.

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

Give every suite the trait `.checksKeptArguments`. It fails a test when an OpenCV object keeps a
matrix argument that its wrapper passes with `keeping: .no`. Then look at what the object does with
it, and pass it with `keeping: .reading` or `.writing`. The rules are next to the helpers in
`Sources/LegoCV/Mat.swift`. `KeptMatrixTests` checks them with a small C++ object, `lcvt_keeper`, and
with `cv::KalmanFilter`.
