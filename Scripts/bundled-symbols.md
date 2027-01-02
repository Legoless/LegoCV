# Linking OpenCV alongside an app's codecs

The build merges the static libraries first so it can rename definitions and
calls together. It runs [opencv-symbols.py](opencv-symbols.py) on each thin
archive. Every external definition, including weak and common symbols, gets
the `legocv_` prefix unless it belongs to the public API or runtime. This
covers assembly objects and header-only code instantiated inside OpenCV.
Neither discovery nor verification uses CMake's compilation database.

The public names include `cv`, `cvflann` and a short list of global functions,
tables and Objective-C symbols. On an upgrade, check installed headers for
new public declarations outside those namespaces. The script recognizes the
Itanium C++ ABI used by Clang and GCC. For standard-library templates the
platform demangler helps distinguish ordinary helpers from specializations
for private types. OpenCV-owned templates keep their names except when the
first argument is a qualified FlatBuffers or Protobuf type. In 5.1.0 this
isolates two specializations used by the DNN importers, the `MatShape`
constructor and `DictValue::arrayString`. Review new dependencies and public
headers when upgrading OpenCV.

LLVM keeps individual archive members so the linker can discard unused code.
The build verifies the names, types and counts of definitions and references
before replacing the archive and publishing `bundled-symbols.map` in the
build directory. To check a finished library independently, run

```sh
python3 Scripts/opencv-symbols.py --check "$archive"
```

The audit checks each architecture of a universal Apple library separately.
It rejects unprefixed private definitions, references using a private symbol's
original spelling and unresolved OpenCV or prefixed calls. The standalone
audit cannot distinguish a system C function from a missing bundled one.
Both builds also link every archive member before packaging. The Apple build
uses the target SDK and the frameworks in `Package.swift`, disables autolinking
and rejects unprefixed SDK zlib names even if a framework could supply them.
Detecting a missing member with no callers requires the original build inputs.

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
On macOS a second client uses the public OpenCV headers with FlatBuffers
23.5.26 and Protobuf 3.21.12. It checks shape dimensions and strings, then
checks the linker map for separate client and importer definitions in both
link orders. The Linux archives do not emit these two specializations.
Keep the test versions different from OpenCV's bundled copies when upgrading.

Run `python3 -B Scripts/tests/test_bundled.py` for the smaller linker fixtures.
They compare function addresses and return values in both link orders, check
thread-local wrappers and nested template arguments, and damage copies of the
archive to exercise standalone verification.
