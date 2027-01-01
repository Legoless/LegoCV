# Linking OpenCV alongside an app's codecs

The build merges the static archives first so it can rename definitions and
calls together. It runs [opencv-symbols.py](opencv-symbols.py) separately for
each architecture. The input list comes from the installed third-party archives
and CMake's compilation database. The latter also covers object libraries
such as MLAS embedded directly in an OpenCV module.

The script uses external definitions, including weak and common symbols.
It also checks C++ scopes from the dependencies and header-only include trees
for templates instantiated by OpenCV. The C++ checks rely on the Itanium ABI
used by Clang and GCC here. On an upgrade, check header-only dependencies
whose namespace differs from their include directory. System imports such as
an SDK-provided zlib have no bundled definitions to rename.

Each build directory retains `bundled-symbols.map`. LLVM rewrites the archive
without combining its members, so the linker can still discard unused code.
The build verifies the names, types and counts of external definitions and
references before replacing the archive. To audit a slice again while its
original dependency inputs are available, run

```sh
python3 Scripts/opencv-symbols.py --check "$archive" "$build" "$install/lib/opencv5/3rdparty"
```

## Client check

Run `Scripts/tests/test-codecs.sh` from the repository root on macOS or
native Linux with Git, CMake, Ninja, a C++17 compiler and the built artifact
in `Artifacts/`. The Linux test also works in the Swift build image with
the same build tools installed. An optional argument selects a different
artifact directory.

The test checks out pinned revisions of zlib 1.3.1, libpng 1.6.56,
libjpeg-turbo 3.1.3 and WebP 1.5.0 under `local/codec-tests/`. It forces both
sets of libraries into the executable so link order cannot hide a collision.
The client and OpenCV each decode the other's PNG, JPEG and WebP output.
The client also checks its zlib version and a compression round trip.
Keep the test versions different from OpenCV's bundled copies when upgrading.
