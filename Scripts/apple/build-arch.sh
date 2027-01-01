#!/bin/bash
set -euo pipefail
umask 077

cd -P "$(dirname "$0")/../.."
source Scripts/opencv.conf
sdk=$1
arch=$2
jobs=$3
install=$4
work=$(cd local/apple && pwd -P)
build="$work/$sdk-$arch"
flags="-ffile-prefix-map=\"$work\"=."

case "$sdk" in
    macosx)                    system=Darwin;   minimum=15.0; xros=OFF ;;
    iphoneos|iphonesimulator)  system=iOS;      minimum=18.0; xros=OFF ;;
    xros|xrsimulator)          system=visionOS; minimum=2.0;  xros=ON ;;
    *) echo "Unknown SDK: $sdk" >&2; exit 1 ;;
esac

# NASM's x86_64 JPEG objects lack LC_BUILD_VERSION. Keep the arm64 NEON code.
jpeg_simd=ON
if [[ $arch == x86_64 ]]; then jpeg_simd=OFF; fi

# Reusing OpenCV's CMake cache changes the JPEG feature checks and the embedded
# module report. Refresh the configuration while letting Ninja reuse objects.
# XROS selects the mobile UIKit and AVFoundation implementations. The LAPACK
# probe also needs Accelerate on its executable link line.
cmake --fresh -S "$work/opencv" -B "$build" -G Ninja -DXROS="$xros" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opencv -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_SYSTEM_NAME="$system" -DCMAKE_SYSTEM_PROCESSOR="$arch" \
    -DCMAKE_OSX_ARCHITECTURES="$arch" -DCMAKE_OSX_SYSROOT="$sdk" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$minimum" \
    -DCMAKE_C_COMPILER="$(xcrun --find clang)" -DCMAKE_CXX_COMPILER="$(xcrun --find clang++)" \
    -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" -DCMAKE_ASM_FLAGS="$flags -g0" \
    -DOPENCV_CMAKE_HOOKS_DIR="$PWD/Scripts/apple" \
    -DBUILD_INFO_SKIP_TIMESTAMP=ON -DBUILD_INFO_SKIP_SYSTEM_VERSION=ON \
    -DBUILD_LIST="$OPENCV_MODULES" -DBUILD_SHARED_LIBS=OFF -DBUILD_opencv_apps=OFF \
    -DBUILD_opencv_highgui=OFF -DWITH_OPENGL=OFF \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    -DBUILD_JAVA=OFF -DBUILD_OBJC=OFF -DBUILD_opencv_python3=OFF \
    -DBUILD_JPEG=ON -DBUILD_PNG=ON -DBUILD_WEBP=ON -DBUILD_TIFF=ON -DBUILD_ZLIB=ON \
    -DENABLE_LIBJPEG_TURBO_SIMD="$jpeg_simd" \
    -DBUILD_PROTOBUF=ON -DBUILD_HARFBUZZ=ON -DCMAKE_DISABLE_FIND_PACKAGE_dlpack=ON \
    -DWITH_AVIF=OFF -DWITH_OPENEXR=OFF -DWITH_JASPER=OFF -DWITH_OPENJPEG=OFF \
    -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_AVFOUNDATION=ON -DWITH_CAP_IOS=OFF \
    -DWITH_OPENCL=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_EIGEN=OFF \
    -DWITH_KLEIDICV=OFF -DWITH_CAROTENE=OFF -DWITH_OBSENSOR=OFF \
    -DBLA_VENDOR=Apple -DOPENCV_LAPACK_FIND_PACKAGE_ONLY=ON \
    -DCMAKE_EXE_LINKER_FLAGS="-framework Accelerate"

cmake --build "$build" --parallel "$jobs"
cmake --install "$build" --prefix "$install" --component dev
cmake --install "$build" --prefix "$install" --component licenses
xcrun libtool -static -D -no_warning_for_no_symbols -o "$install/libCOpenCV.a" \
    "$install/lib/"*.a "$install/lib/opencv5/3rdparty/"*.a
xcrun lipo -verify_arch "$arch" "$install/libCOpenCV.a"
xcrun python3 Scripts/apple/check-archive.py "$install/libCOpenCV.a" "$sdk" "$minimum"

# A failed tool must stop the build. Only grep's "no match" status is a pass.
reject_matches() {
    local problem=$1 result=0
    shift
    LC_ALL=C grep -q "$@" || result=$?
    if (( result == 0 )); then
        echo "Found $problem in $sdk $arch" >&2
        exit 1
    fi
    (( result == 1 )) || exit "$result"
}

# Inspect each architecture separately before lipo combines them.
xcrun strings -a "$install/libCOpenCV.a" > "$install/strings.txt"
reject_matches "a build-machine path" -F -e "$PWD/" -e "$HOME/" -e /Users/ -e /Applications/ \
    -e /Volumes/ -e /private/tmp/ -e /private/var/ -e /opt/homebrew/ -e /usr/local/ -e /var/folders/ \
    -e /Library/Developer/ "$install/strings.txt"
xcrun nm -gj "$install/libCOpenCV.a" > "$install/symbols.txt"
reject_matches "a window API" -E 'viz3d|highgui|imshow|namedWindow' "$install/symbols.txt"
