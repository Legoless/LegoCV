# OpenCV for Linux

Run these commands from the repository root with Git, Bash and Docker.
The tests need Docker to run both arm64 and amd64 containers, using emulation
for the other architecture.

```sh
Scripts/build-opencv-linux.sh
Scripts/linux/test.sh
SWIFT_TAG=6.4.4-rhel-ubi9 Scripts/linux/test.sh
```

The build checks the release tag against [opencv.conf](../opencv.conf) and
uses the native compiler and a cross compiler in the official Swift 6.4.4
Ubuntu 22.04 image. `JOBS` controls the total compile jobs across both builds
(default 6, maximum 12). Each run gets a fresh source tree and build logs in
`local/linux/`. A successful run moves the previous bundle there and puts
`COpenCV.artifactbundle` in `Artifacts/`. Two clean runs produce identical
archives.

`test.sh` builds a small SwiftPM package against the bundle in an unmodified
Swift image for each architecture and runs its tests. It also links the whole
archive into a shared object there, which shows the newest C and C++ runtime
symbols any use of OpenCV can need. On RHEL UBI 9 these are `GLIBC_2.34`,
`GLIBCXX_3.4.29` and `CXXABI_1.3.13`, which RHEL 9 and Amazon Linux 2023,
the oldest distributions Swift 6.4 supports, both provide.

The bundle contains one static archive per GNU/Linux target, identical
headers shared by both targets, and the licences. OpenCV 5.1.0 makes
`highgui` a required dependency of `ptcloud` for its `viz3d` windows.
The script removes that window API from the temporary clone and checks that
all the configured modules, including the rest of `ptcloud`, are present.
KleidiCV and Carotene are disabled, as in the Apple build, so arm64 Linux
runs the same OpenCV code as the Apple build that made the shared reference
results; KleidiCV would also be an extra download from outside OpenCV's
source tree with its own licence. The video backends are Linux V4L2 and
OpenCV's built-in MJPEG. Camera hardware is unnecessary for the tests.

The pinned Swift build image includes `llvm-nm`, `llvm-objcopy` and GNU `c++filt`. The
[symbol check](../opencv-symbols.py) prefixes the bundled libraries' names in
each archive before the whole-archive link. The [codec client test](../bundled-symbols.md)
exercises a second set of libraries in the same process.

## Licences

`licenses/` has OpenCV's `LICENSE` and `COPYRIGHT`, the notices OpenCV installs
for its bundled libraries, the libwebp and MLAS licences it leaves out, and
`OpenCV-source-notices.txt`. OpenCV also compiles in adapted code whose
notices exist only inside its source files. The build runs
[opencv-notices.py](../opencv-notices.py) on the compilation databases of both
slices and the installed headers to collect them; its command line is at the
top of the script, and the Apple build uses the same script. It fails if a
known author of adapted code is compiled in but missing from the notices.

## SwiftPM

Use one binary target named `COpenCV`. Select it when the manifest runs so
SwiftPM never needs the other host's artifact. This covers native Linux and
Apple builds on a Mac. Cross-compiling Swift from a Mac to Linux would need
a different selection mechanism.

```swift
#if os(Linux)
let openCV = Target.binaryTarget(name: "COpenCV", path: "Artifacts/COpenCV.artifactbundle")
let openCVLinkerSettings: [LinkerSetting] = [.linkedLibrary("stdc++"), .linkedLibrary("m")]
#else
let openCV = Target.binaryTarget(name: "COpenCV", path: "Artifacts/COpenCV.xcframework")
// Keep the Apple linker settings here.
#endif
```

Use `openCV` in the targets array. Give the C++17 bridge and any C++ reference
program a dependency on `COpenCV` and the matching `openCVLinkerSettings`.
The bundle supplies C++ headers to those targets. Swift imports the bridge's
C header. No C++ interoperability setting is needed. A release manifest can
replace each local path with the URL and checksum of a ZIP containing that
artifact at the top level. Keep the licences in the ZIP.

[SE-0482](https://github.com/swiftlang/swift-evolution/blob/main/proposals/0482-swiftpm-static-library-binary-target-non-apple-platforms.md)
limits its compatibility guarantee to the C runtime. The Linux tests check
the additional C++ and math linkage in plain Swift images. Prelinking the
bridge would require a new binary for every bridge change. A system library
would require an OpenCV 5 install and, for static builds, the libraries from
`Libs.private` in `opencv5.pc`.
