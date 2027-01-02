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

checkout_sources() {
    local name=$1 repo=$2 tag=$3 commit=$4
    local clone="$PWD/local/codec-tests/$name-$commit"
    if [[ ! -d $clone ]]; then
        git -c advice.detachedHead=false clone -q --depth 1 --branch "$tag" "https://github.com/$repo.git" "$clone"
    fi
    [[ $(git -C "$clone" rev-parse HEAD) == "$commit" ]] || { echo "Unexpected $name revision" >&2; exit 1; }
    mkdir "$work/$name-src"
    git -C "$clone" archive HEAD | tar -xf - -C "$work/$name-src"
}

build() {
    local name=$1 target=$5
    checkout_sources "$1" "$2" "$3" "$4"
    shift 5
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
    frameworks=(-framework Accelerate -framework AppKit -framework AVFoundation -framework Foundation
                -framework CoreGraphics -framework CoreMedia -framework CoreVideo)
    link+=("${frameworks[@]}")

    # The Apple importers emit two weak specializations also reachable from
    # public headers. Correct values alone don't prove which copy was called.
    checkout_sources flatbuffers google/flatbuffers v23.5.26 0100f6a5779831fa7a651e4b67ef389a8752bd9b
    checkout_sources protobuf protocolbuffers/protobuf v3.21.12 f0dc78d7e6e331b8c6bb2d5283e06aa26883ca7c
    xcrun clang++ -std=c++17 -O2 -I"$headers" -I"$work/flatbuffers-src/include" -I"$work/protobuf-src/src" \
        -c Scripts/tests/iterator-client.cpp -o "$work/iterators.o"
    status=0
    for order in app-first opencv-first; do
        inputs=(-Xlinker -force_load -Xlinker "$archive")
        if [[ $order == app-first ]]; then
            inputs=("$work/iterators.o" "${inputs[@]}")
        else
            inputs+=("$work/iterators.o")
        fi
        xcrun clang++ "${inputs[@]}" "${frameworks[@]}" -Xlinker -map -Xlinker "$work/$order.map" -o "$work/$order"
        "$work/$order"
        # Match the linker's object index to the owner of each live definition.
        LC_ALL=C awk -F '[][]' '/^\[/ { file[$2+0]=$3 }
            /^0x/ && /8MatShapeC2IN11flatbuffers|11arrayStringIN6google8protobuf/ { print file[$2+0], $3 }
        ' "$work/$order.map" > "$work/$order.providers"
        for type in 8MatShapeC2IN11flatbuffers 11arrayStringIN6google8protobuf; do
            if ! grep -Eq "/iterators\.o +__ZN2cv.*$type" "$work/$order.providers" ||
               ! grep -Eq "/libCOpenCV\.a\(.*\) +_legocv__ZN2cv.*$type" "$work/$order.providers"; then
                echo "$order: expected separate app and OpenCV definitions of $type" >&2
                status=1
            fi
        done
    done
    if (( status )); then exit 1; fi
else
    link=(-Wl,--whole-archive "${libs[@]}" -Wl,--no-whole-archive -pthread -lm)
fi
"${CXX:-c++}" -std=c++17 -O2 -I"$headers" -I"$work/png-src" -I"$work/png" \
    -I"$work/zlib" -I"$work/jpeg-src/src" -I"$work/jpeg" -I"$work/webp-src/src" \
    Scripts/tests/codec-client.cpp "${link[@]}" -o "$work/client"
"$work/client"
