# Running CI locally

Start at the package root. Run the build command again if the OpenCV pin, build
scripts or toolchain change. After a pin change, first move the old Apple source
checkout at `local/apple/opencv` aside. The Apple build checks that checkout and
only clones the pinned tag when the directory is absent. Move `local/opencv`
aside too if it holds the previous checkout for the generator.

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
the memory tests. Debug also runs every `Tests/check-*.sh` client check.
The MatElement check is required, as is `Tests/check-client.sh` when the
generator is present.
For one configuration use `Scripts/ci/test-swift.sh address`
on macOS or `Scripts/ci/test-linux.sh address` on Linux. The sanitizer instruments
the package and its tests. The cached OpenCV libraries are ordinary release builds.
On Linux the empty XCTest process in Swift 6.4.4 leaks its own suite. The sanitizer
run launches only Swift Testing and still compares results against discovery from
both frameworks. Adding an XCTest without running it will fail that comparison.

The checks compare the tests discovered by SwiftPM or Xcode with xUnit, the
Swift Testing event stream, serial XCTest output and Xcode result bundles.
Missing or duplicate tests, skips, known issues and expected failures fail the
run. Reports go under `local/ci/`. The Actions summary counts suites, tests and
individual cases per configuration. An ordinary test is one case. A test with
three inputs is three cases. Compare these counts across platforms to spot
tests that were never discovered.
Run `python3 -B Scripts/ci/run_python_tests.py Scripts/ci` to test the CI helpers
without OpenCV. The same runner accepts `Scripts/tests` on macOS and
`Scripts/generate/tests` when present. It rejects an empty suite, skips,
expected failures, unexpected successes and early exits during discovery or
test execution.

## GitHub Actions

One Mac builds or restores the XCFramework and runs the three Apple checks.
Each platform still runs if another platform fails. One Linux job prepares the
bundle for the two native test runners. Only the finished framework and bundle
go into the cache, using keys from `Scripts/ci/opencv-key.sh`. The key includes
new tracked helpers under `Scripts/` by default, excluding documentation, tests,
the generator and CI files unrelated to the toolchain. Missing inputs or failed
version checks stop the job. The Apple key records the NASM or Yasm
version, or its absence. Before caching a Linux build, CI compares apt's plan
with the package versions that dpkg actually configured in the Swift image.
A pull request can reuse its base branch's caches.
New caches built for a pull request stay in its merge ref, including on forks.
The workflow never uploads the binaries as release or workflow artifacts.

The generated bindings check runs when the generator or generated sources are
present. Its command is `Scripts/generate/generate.py --check`.
