# Building OpenCV for Apple platforms

Run `Scripts/build-opencv-apple.sh` with Xcode, CMake and Ninja. The
`--macos-only` option replaces the XCFramework with just the Mac slice.
Architectures build one at a time, each using up to `JOBS` compile jobs (1–12).

## Linking other static libraries

The [symbol check](../opencv-symbols.py) gives bundled libraries private
linker names before `lipo` combines architectures. An app can link its own
codecs. OpenCV entry points and system imports keep their original names.

Xcode supplies `llvm-nm` and `llvm-cxxfilt`. On first use [llvm-objcopy.sh](llvm-objcopy.sh)
downloads the host's [pinned LLVM tools package](https://static.rust-lang.org/dist/channel-rust-1.93.0.toml),
checks its SHA-256 and extracts only `llvm-objcopy` into `local/apple/`.
The wrapper verifies the executable's own SHA-256 before every invocation.
There is no Rust installation step. For an offline build, set
`LLVM_OBJCOPY` to an existing LLVM 21 executable.

Run `Scripts/tests/test-codecs.sh` after building. See the
[shared verification instructions](../bundled-symbols.md) for what it checks.
