# Running CI locally

Start at the package root. Use the same OpenCV build as the package tests. Run the
build command again if the pin, build scripts or toolchain change.

On macOS, install Xcode with iOS and visionOS simulator runtimes, CMake and Ninja.

```sh
Scripts/build-opencv-apple.sh
Scripts/ci/test-apple.sh macOS
Scripts/ci/test-apple.sh iOS
Scripts/ci/test-apple.sh visionOS
```

For macOS alone, the faster `Scripts/build-opencv-apple.sh --macos-only` suffices.
Device builds compile the tests with signing off. Each simulator run picks the newest
available runtime for an iPhone or Apple Vision Pro.

On a Linux host with Docker, use the [two-architecture bundle](../linux/README.md).
The tests run on the host's own architecture in the pinned Swift image.

```sh
Scripts/build-opencv-linux.sh
Scripts/ci/test-linux.sh
```

The macOS and Linux commands run debug, release and AddressSanitizer, including
the memory tests. Debug also checks MatElement conformances from a client.
For one configuration use `Scripts/ci/test-swift.sh address`
on macOS or `Scripts/ci/test-linux.sh address` on Linux. The sanitizer instruments
the package and its tests. The cached OpenCV libraries are ordinary release builds.
On Linux the empty XCTest process in Swift 6.4.4 leaks its own suite. The sanitizer
run launches only Swift Testing and still compares results against discovery from
both frameworks. Adding an XCTest without running it will fail that comparison.

The checks compare the tests discovered by SwiftPM or Xcode with the names in
xUnit, the XCTest log or the result bundle. A missing, disabled or skipped test
fails the run, as does an empty report. Reports go under `local/ci/`.
Run `python3 -B -m unittest discover -s Scripts/ci` to test the CI helpers without OpenCV.

## GitHub Actions

One Mac builds or restores the XCFramework and runs the three Apple checks.
Each platform still runs if another platform fails. One Linux job prepares the
bundle for the two native test runners. Only the finished framework and bundle
go into the cache, using keys from `Scripts/ci/opencv-key.sh`.
A pull request can reuse its base branch's caches.
New caches built for a pull request stay in its merge ref, including on forks.
The workflow never uploads the binaries as release or workflow artifacts.

The generated bindings check runs when the generator or generated sources are
present. Its command is `Scripts/generate/generate.py --check`.
