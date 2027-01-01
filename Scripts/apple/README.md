# Building OpenCV for Apple platforms

Run `Scripts/build-opencv-apple.sh` with Xcode, CMake and Ninja. The
`--macos-only` option replaces the XCFramework with just the Mac slice.
Architectures build one at a time, each using up to `JOBS` compile jobs (1–12).

## Linking other static libraries

An app linking a second static copy of libpng, zlib, libjpeg, libtiff, libwebp
or HarfBuzz can get duplicate symbols. In a separate experiment, prefixing
symbols defined only by these libraries with `llvm-objcopy --redefine-syms`
fixed the conflicts while preserving individual archive members. This needs
an LLVM tool and a symbol map per architecture. The build leaves the names
unchanged. [Issue #39](https://github.com/Legoless/LegoCV/issues/39) tracks the decision.
