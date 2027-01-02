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
    macosx)                    system=Darwin;   minimum=15.0; xros=OFF; os=macos; ui=AppKit ;;
    iphoneos|iphonesimulator)  system=iOS;      minimum=18.0; xros=OFF; os=ios;   ui=UIKit ;;
    xros|xrsimulator)          system=visionOS; minimum=2.0;  xros=ON;  os=xros;  ui=UIKit ;;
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
LLVM_OBJCOPY=${LLVM_OBJCOPY:-Scripts/apple/llvm-objcopy.sh} xcrun python3 Scripts/opencv-symbols.py \
    "$install/libCOpenCV.a" "$build"
xcrun lipo -verify_arch "$arch" "$install/libCOpenCV.a"
xcrun python3 Scripts/apple/check-archive.py "$install/libCOpenCV.a" "$sdk" "$minimum"

# Pull in even the members a client smoke test wouldn't use. Allow only the
# dependencies declared by Package.swift, ignoring object-file autolinks.
target="$arch-apple-$os$minimum"
if [[ $sdk == *simulator ]]; then target+=-simulator; fi
xcrun --sdk "$sdk" clang++ -target "$target" -dynamiclib -Wl,-ignore_auto_link,-no_implicit_dylibs \
    -Xlinker -force_load -Xlinker "$install/libCOpenCV.a" -framework Accelerate \
    -framework AVFoundation -framework CoreGraphics -framework CoreMedia -framework CoreVideo \
    -framework Foundation -framework "$ui" -o /dev/null
