#!/usr/bin/env bash
# Runs inside the Swift image, with a fresh /work for each invocation.
set -euo pipefail
source /scripts/opencv.conf

if [[ $# == 3 ]]; then
    case $(uname -m) in
        aarch64) cross=g++-x86-64-linux-gnu ;;
        x86_64) cross=g++-aarch64-linux-gnu ;;
        *) echo "Unsupported build host: $(uname -m)" >&2; exit 1 ;;
    esac
    apt-get -qq update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        cmake ninja-build nasm g++ "$cross"
    # Keep the working files owned by the caller on Linux as well as macOS.
    exec setpriv --reuid "$1" --regid "$2" --clear-groups bash "$0" "$3"
fi

umask 077
export LC_ALL=C HOME=/work
bundle=/work/COpenCV.artifactbundle
src=/work/opencv
mkdir "$bundle"

# Stop when grep finds a match, and also when grep itself fails: under
# pipefail, `if cmd | grep` would treat a failing cmd as "nothing found".
forbid() {
    local message=$1 status=0
    shift
    grep "$@" || status=$?
    case $status in
        0) echo "$message" >&2; exit 1 ;;
        1) ;;
        *) echo "grep failed with status $status: $message" >&2; exit 1 ;;
    esac
}

# In 5.1.0, ptcloud requires highgui only for its viz3d windows. Disabling
# highgui alone drops all of ptcloud. Exclude the window API from this clone.
ptcloud=$src/modules/ptcloud
mkdir /work/excluded
mv "$ptcloud/src/viz3d" "$ptcloud/include/opencv2/ptcloud/viz3d.hpp" \
   "$ptcloud/test/test_viz3d.cpp" /work/excluded/
sed -i -e '/^# viz3d/c# Modified for LegoCV: omit the viz3d window API.' \
       -e 's/ opencv_highgui$//' "$ptcloud/CMakeLists.txt"
# The installed header keeps its line count and states where it came from.
sed -i -e '\|^#include "opencv2/ptcloud/viz3d.hpp"|c// LegoCV omits window APIs from OpenCV'"'"'s modules/ptcloud/include/opencv2/ptcloud.hpp.' \
       -e 's/in the layout cv::viz3d::showGaussianSplats expects, see/in the layout described by/' \
    "$ptcloud/include/opencv2/ptcloud.hpp"
# One comment in src/splat.hpp still mentions the viz3d shaders. Nothing may
# include or call viz3d, and no installed header may mention it (checked below).
forbid "viz3d is still used in ptcloud" \
    -rnE 'viz3d(/|\.hpp|::)' "$ptcloud/include" "$ptcloud/src" "$ptcloud/test"

build_slice() {
    local arch=$1 jobs=$2
    local triple=$arch-linux-gnu build=/work/$arch install=/work/$arch/install
    local slice=$bundle/$arch
    local flags="-ffile-prefix-map=/work/opencv=opencv -ffile-prefix-map=$build=build -ffile-prefix-map=/usr/=system/"
    local options=()
    if [[ $arch != "$(uname -m)" ]]; then
        options+=(-DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR="$arch"
                  -DCMAKE_FIND_ROOT_PATH="/usr/$triple"
                  -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER
                  -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=ONLY
                  -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY)
    fi
    cmake -S "$src" -B "$build" -G Ninja "${options[@]}" \
        -DCMAKE_C_COMPILER="$triple-gcc" -DCMAKE_CXX_COMPILER="$triple-g++" \
        -DCMAKE_ASM_COMPILER="$triple-gcc" -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local -DENABLE_PIC=ON -DBUILD_SHARED_LIBS=OFF \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DOPENCV_VCSVERSION="$OPENCV_VERSION" -DOPENCV_DOWNLOAD_PATH="$build/downloads" \
        -DBUILD_INFO_SKIP_TIMESTAMP=ON -DBUILD_INFO_SKIP_SYSTEM_VERSION=ON \
        -DBUILD_LIST="$OPENCV_MODULES" -DBUILD_opencv_highgui=OFF \
        -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
        -DBUILD_JAVA=OFF -DBUILD_opencv_python3=OFF -DOPENCV_PYTHON_SKIP_DETECTION=ON \
        -DBUILD_JPEG=ON -DBUILD_PNG=ON -DBUILD_WEBP=ON -DBUILD_TIFF=ON -DBUILD_ZLIB=ON \
        -DBUILD_PROTOBUF=ON -DBUILD_HARFBUZZ=ON -DWITH_V4L=ON \
        -DWITH_AVIF=OFF -DWITH_OPENEXR=OFF -DWITH_JASPER=OFF -DWITH_OPENJPEG=OFF \
        -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_OBSENSOR=OFF -DWITH_VA=OFF -DWITH_VA_INTEL=OFF \
        -DWITH_OPENCL=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_KLEIDICV=OFF -DWITH_CAROTENE=OFF \
        -DWITH_EIGEN=OFF -DWITH_LAPACK=OFF -DWITH_GTK=OFF -DWITH_VTK=OFF \
        -DOPENCV_GENERATE_PKGCONFIG=ON

    local modules
    modules=$(sed -n 's/^#define HAVE_OPENCV_//p' "$build/opencv2/opencv_modules.hpp" |
        tr '[:upper:]' '[:lower:]' | sort | paste -sd,)
    if [[ $modules != "$OPENCV_MODULES" ]]; then
        echo "Expected $OPENCV_MODULES, configured $modules" >&2
        exit 1
    fi
    if ! grep -q '^HAVE_CAMV4L2:INTERNAL=1$' "$build/CMakeCache.txt"; then
        echo "Missing Linux V4L2 headers for $arch" >&2
        exit 1
    fi

    # __FILE__ is mapped by the compiler. These strings are literals from CMake.
    sed -i -E '/(CMake build tool|Compiler:|flags \(|Python \(for build\)|Install to:)/d' \
        "$build/modules/core/version_string.inc"
    sed -i -e '/^#define OPENCV_INSTALL_PREFIX/d' \
           -e 's|^#define OPENCV_BUILD_DIR .*|#define OPENCV_BUILD_DIR ""|' \
           -e 's|\.\./opencv/||g' "$build/opencv_data_config.hpp"

    cmake --build "$build" --parallel "$jobs"
    cmake --install "$build" --prefix "$install"
    find "$install/include" -iname '*highgui*' > "$build/highgui-headers.txt"
    forbid "Found highgui headers for $arch" . "$build/highgui-headers.txt"
    forbid "Found viz3d in the installed headers for $arch" -rn viz3d "$install/include"
    mkdir "$slice"

    # MRI ADDLIB keeps all objects, even when two archives use the same filename.
    local archive=$slice/libCOpenCV.a
    {
        echo "CREATE $archive"
        printf 'ADDLIB %s\n' "$install"/lib/*.a "$install"/lib/opencv5/3rdparty/*.a
        echo SAVE
        echo END
    } | "$triple-ar" -M
    # NASM records absolute filenames even with GCC's prefix maps.
    "$triple-strip" --strip-debug "$archive"
    python3 /scripts/opencv-symbols.py "$archive" "$build" "$install/lib/opencv5/3rdparty"
    # Force the linker to check every object for unresolved symbols and non-PIC code.
    "$triple-g++" -shared -Wl,-z,defs -Wl,--whole-archive "$archive" -Wl,--no-whole-archive \
        -o "$build/audit.so"
    # /tmp/ and /var/tmp/ are runtime defaults in cv::tempfile and the cache.
    strings -a "$archive" > "$build/strings.txt"
    forbid "Found build paths in $archive" \
        -E '/(work|scripts|home|root|Users|usr/(bin|include|lib|local))/' "$build/strings.txt"
    "$triple-nm" -C "$archive" > "$build/symbols.txt"
    forbid "Found window API symbols in $archive" -E 'viz3d|highgui|imshow|namedWindow' "$build/symbols.txt"
    sha256sum "$archive"
    readelf -d "$build/audit.so" | grep NEEDED
    # These are the newest versions in this image. Scripts/linux/test.sh links
    # the archive again in each test image to show what a user's system needs.
    readelf -V "$build/audit.so" | grep -oE '(GLIBCXX|GLIBC|CXXABI)_[0-9.]+' | sort -Vu |
        awk -F_ '{ max[$1]=$0 } END { print "Linked here:", max["GLIBC"], max["GLIBCXX"], max["CXXABI"] }'
}

jobs=$1
if (( jobs == 1 )); then
    build_slice aarch64 1
    build_slice x86_64 1
else
    build_slice aarch64 "$((jobs / 2))" >aarch64.log 2>&1 & arm=$!
    build_slice x86_64 "$((jobs - jobs / 2))" >x86_64.log 2>&1 & x86=$!
    status=0
    wait "$arm" || status=1
    wait "$x86" || status=1
    tail -n 10 aarch64.log x86_64.log
    if (( status )); then exit 1; fi
fi

diff -qr aarch64/install/include/opencv5 x86_64/install/include/opencv5
cp -R aarch64/install/include/opencv5 "$bundle/include"
licenses=$bundle/licenses
diff -qr aarch64/install/share/licenses/opencv5 x86_64/install/share/licenses/opencv5
cp -R aarch64/install/share/licenses/opencv5 "$licenses"
cp "$src/LICENSE" "$src/COPYRIGHT" "$licenses"
# OpenCV's licenses install component omits these two vendored libraries.
cp "$src/3rdparty/libwebp/COPYING" "$licenses/libwebp-COPYING"
cp "$src/3rdparty/mlas/LICENSE" "$licenses/mlas-LICENSE"
# Notices of adapted code that exist only inside OpenCV's own source files.
python3 /scripts/opencv-notices.py --source "$src" \
    --compile-commands aarch64/compile_commands.json \
    --compile-commands x86_64/compile_commands.json \
    --headers "$bundle/include" --output "$licenses/OpenCV-source-notices.txt"
cat > "$licenses/NOTICE" <<EOF
OpenCV $OPENCV_VERSION ($OPENCV_COMMIT), built without ptcloud's viz3d window API.
LegoCV prefixes the linker names of bundled dependencies.
This software is based in part on the work of the Independent JPEG Group.
OpenCV-source-notices.txt has the notices found in the compiled OpenCV sources.
EOF
cat > "$bundle/info.json" <<EOF
{
  "schemaVersion": "1.0",
  "artifacts": {
    "COpenCV": {
      "type": "staticLibrary",
      "version": "$OPENCV_VERSION",
      "variants": [
        {
          "path": "aarch64/libCOpenCV.a",
          "supportedTriples": ["aarch64-unknown-linux-gnu"],
          "staticLibraryMetadata": { "headerPaths": ["include"] }
        },
        {
          "path": "x86_64/libCOpenCV.a",
          "supportedTriples": ["x86_64-unknown-linux-gnu"],
          "staticLibraryMetadata": { "headerPaths": ["include"] }
        }
      ]
    }
  }
}
EOF
