#!/usr/bin/env bash
# Link the whole archive with a client's own pinned codecs on macOS or Linux.
# Run from the repository root. An optional argument selects another Artifacts directory.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
artifacts=${1:-Artifacts}
case $(uname -s) in
    Darwin)
        slice="$artifacts/COpenCV.xcframework/macos-arm64_x86_64"
        headers="$slice/Headers"
        export MACOSX_DEPLOYMENT_TARGET=15.0
        ;;
    Linux)
        slice="$artifacts/COpenCV.artifactbundle/$(uname -m)"
        headers="$artifacts/COpenCV.artifactbundle/include"
        ;;
    *) echo "Expected macOS or Linux" >&2; exit 1 ;;
esac
archive="$slice/libCOpenCV.a"
test -s "$archive" || { echo "Missing $archive" >&2; exit 1; }
mkdir -p local/codec-tests
work=$(mktemp -d "$PWD/local/codec-tests/build.XXXXXXXX")
echo "Building the client in ${work#"$PWD/"}"

build() {
    local name=$1 repo=$2 tag=$3 commit=$4 target=$5
    shift 5
    local clone="$PWD/local/codec-tests/$name-$commit"
    if [[ ! -d $clone ]]; then
        git -c advice.detachedHead=false clone -q --depth 1 --branch "$tag" "https://github.com/$repo.git" "$clone"
    fi
    [[ $(git -C "$clone" rev-parse HEAD) == "$commit" ]] || { echo "Unexpected $name revision" >&2; exit 1; }
    mkdir "$work/$name-src"
    git -C "$clone" archive HEAD | tar -xf - -C "$work/$name-src"
    cmake -S "$work/$name-src" -B "$work/$name" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DBUILD_SHARED_LIBS=OFF "$@"
    cmake --build "$work/$name" --target "$target" --parallel "${JOBS:-4}"
}

build zlib madler/zlib v1.3.1 51b7f2abdade71cd9bb0e7a373ef2610ec6f9daf zlibstatic
# Keep the public header beside this build's generated zconf.h.
cp "$work/zlib-src/zlib.h" "$work/zlib/"
build png pnggroup/libpng v1.6.56 d5515b5b8be3901aac04e5bd8bd5c89f287bcd33 png_static \
    -DPNG_SHARED=OFF -DPNG_TOOLS=OFF -DPNG_TESTS=OFF \
    -DZLIB_LIBRARY="$work/zlib/libz.a" -DZLIB_INCLUDE_DIR="$work/zlib"
build jpeg libjpeg-turbo/libjpeg-turbo 3.1.3 af9c1c268520a29adf98cad5138dafe612b3d318 jpeg-static \
    -DENABLE_SHARED=OFF -DWITH_SIMD=OFF -DWITH_TURBOJPEG=OFF -DWITH_TOOLS=OFF -DWITH_TESTS=OFF
build webp webmproject/libwebp v1.5.0 a4d7a715337ded4451fec90ff8ce79728e04126c webp

libs=("$archive" "$work/png/libpng16.a" "$work/zlib/libz.a" "$work/jpeg/libjpeg.a"
      "$work/webp/libwebp.a" "$work/webp/libsharpyuv.a")
if [[ $(uname -s) == Darwin ]]; then
    link=()
    for lib in "${libs[@]}"; do link+=(-Xlinker -force_load -Xlinker "$lib"); done
    link+=(-framework Accelerate -framework AppKit -framework AVFoundation -framework Foundation
           -framework CoreGraphics -framework CoreMedia -framework CoreVideo)
else
    link=(-Wl,--whole-archive "${libs[@]}" -Wl,--no-whole-archive -pthread -lm)
fi
"${CXX:-c++}" -std=c++17 -O2 -I"$headers" -I"$work/png-src" -I"$work/png" \
    -I"$work/zlib" -I"$work/jpeg-src/src" -I"$work/jpeg" -I"$work/webp-src/src" \
    Scripts/tests/codec-client.cpp "${link[@]}" -o "$work/client"
"$work/client"
