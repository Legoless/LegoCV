#!/bin/bash
# Requires Xcode, CMake and Ninja. Run with --macos-only for a local SwiftPM build.
# Both modes replace Artifacts/COpenCV.xcframework. JOBS sets the total job limit.
set -euo pipefail
umask 077
cd -P "$(dirname "$0")/.."
source Scripts/opencv.conf

case "${1:-}" in
    "") sdks=(macosx iphoneos iphonesimulator xros xrsimulator) ;;
    --macos-only) sdks=(macosx) ;;
    *) echo "Usage: $0 [--macos-only]" >&2; exit 2 ;;
esac
jobs=${JOBS:-12}
if (( $# > 1 )) || ! [[ $jobs =~ ^([1-9]|1[0-2])$ ]]; then
    echo "Usage: JOBS=1..12 $0 [--macos-only]" >&2
    exit 2
fi

mkdir -p local/apple Artifacts
work=$(cd local/apple && pwd -P)
src="$work/opencv"
if [[ ! -d "$src" ]]; then
    git clone --depth 1 --branch "$OPENCV_VERSION" --single-branch "$OPENCV_REPOSITORY" "$src"
fi
# OpenCV creates .cache/ during configuration. Other ignored files can change
# the sources picked up by its recursive globs.
changes=$(git -C "$src" status --porcelain --ignored --untracked-files=normal)
if [[ $(git -C "$src" rev-parse HEAD) != "$OPENCV_COMMIT" ||
      $(git -C "$src" rev-parse "refs/tags/$OPENCV_VERSION^{commit}") != "$OPENCV_COMMIT" ||
      ( -n $changes && $changes != '!! .cache/' ) ]]; then
    echo "Expected a clean checkout of OpenCV $OPENCV_VERSION at $OPENCV_COMMIT in local/apple/opencv" >&2
    exit 1
fi

echo "OpenCV $OPENCV_VERSION ($OPENCV_COMMIT), $jobs jobs"
framework=COpenCV.xcframework
stage=$(mktemp -d "$work/stage.XXXXXXXX")
builders=
cleanup_stage() {
    local pid
    for pid in $builders; do kill -TERM -- "-$pid" 2>/dev/null || true; done
    for pid in $builders; do wait "$pid" 2>/dev/null || true; done
    if [[ -d "$stage/previous" && ! -e "Artifacts/$framework" ]]; then
        mv "$stage/previous" "Artifacts/$framework" || return 1
    fi
    rm -rf "$stage"
}
trap cleanup_stage EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

build_arch() {
    local log="$work/$1-$2.log"
    echo "Building $1 $2 ($3 jobs), see local/apple/$1-$2.log"
    nice Scripts/apple/build-arch.sh "$1" "$2" "$3" "$stage/$1-$2" > "$log" 2>&1 &
    builders="$builders $!"
}

wait_for_builders() {
    local pid
    for pid in $builders; do
        wait "$pid" || { tail -n 50 "$work/$sdk-"*.log >&2; exit 1; }
    done
    builders=
}

inputs=()
notice_inputs=(--source "$src")
for sdk in "${sdks[@]}"; do
    # Generic Xcode destinations request both architectures on both simulators.
    case "$sdk" in
        macosx|iphonesimulator|xrsimulator) archs=(arm64 x86_64) ;;
        *) archs=(arm64) ;;
    esac

    # Give each builder its own process group so a signal also stops CMake.
    set -m
    if (( ${#archs[@]} == 2 && jobs > 1 )); then
        build_arch "$sdk" arm64 "$((jobs / 2))"
        build_arch "$sdk" x86_64 "$((jobs - jobs / 2))"
        wait_for_builders
    else
        for arch in "${archs[@]}"; do
            build_arch "$sdk" "$arch" "$jobs"
            wait_for_builders
        done
    fi
    set +m

    # Show OpenCV's configuration report after feature detection.
    for arch in "${archs[@]}"; do
        echo "$sdk $arch"
        grep -E '^-- +(Configuration|Built as dynamic libs\?|3rdparty dependencies|To be built|Disabled|Applications|JPEG|PNG|SIMD Support( Request)?|AVFoundation|Intel IPP|Lapack):' \
            "$work/$sdk-$arch.log"
    done

    headers="$stage/$sdk-arm64/include/opencv5"
    library="$stage/$sdk-arm64/libCOpenCV.a"
    if (( ${#archs[@]} == 2 )); then
        # A universal library can expose only one set of public headers.
        diff -qr "$headers" "$stage/$sdk-x86_64/include/opencv5"
        mkdir "$stage/$sdk"
        xcrun lipo -create "$library" "$stage/$sdk-x86_64/libCOpenCV.a" \
            -output "$stage/$sdk/libCOpenCV.a"
        library="$stage/$sdk/libCOpenCV.a"
    fi
    inputs+=(-library "$library" -headers "$headers")
    notice_inputs+=(--headers "$headers")
    for arch in "${archs[@]}"; do
        notice_inputs+=(--compile-commands "$work/$sdk-$arch/compile_commands.json")
    done
    echo "$sdk: $(xcrun lipo -archs "$library"), $(stat -f %z "$library") bytes"
done

xcodebuild -create-xcframework "${inputs[@]}" -output "$stage/$framework"
# Xcode emits the same slices in a different order between invocations.
xcrun python3 - "$stage/$framework/Info.plist" <<'PY'
import plistlib
import sys
from pathlib import Path

path = Path(sys.argv[1])
plist = plistlib.loads(path.read_bytes())
plist["AvailableLibraries"].sort(key=lambda entry: entry["LibraryIdentifier"])
path.write_bytes(plistlib.dumps(plist))
PY

# OpenCV's licenses component omits its own notices, libwebp and vendored MLAS.
licenses="$stage/$framework/Licenses"
mkdir "$licenses"
for notices in "$stage"/*/share/licenses/opencv5; do
    cp "$notices/"* "$licenses/"
done
cp "$src/LICENSE" "$src/COPYRIGHT" "$licenses/"
cp "$src/3rdparty/libwebp/COPYING" "$licenses/libwebp-COPYING"
cp "$src/3rdparty/mlas/LICENSE" "$licenses/mlas-LICENSE"
cp "$src/3rdparty/mlas/README.md" "$licenses/mlas-README.md"
cat > "$licenses/NOTICE" <<EOF
OpenCV $OPENCV_VERSION ($OPENCV_COMMIT) was modified for LegoCV.
The build removes the viz3d window API from ptcloud and remaps local build paths.
This software is based in part on the work of the Independent JPEG Group.
EOF
# Some third-party notices appear only in the source files OpenCV compiled.
nice xcrun python3 Scripts/opencv-notices.py "${notice_inputs[@]}" \
    --output "$licenses/OpenCV-source-notices.txt"

if [[ -e Artifacts/$framework ]]; then
    mv "Artifacts/$framework" "$stage/previous"
fi
mv "$stage/$framework" Artifacts/
echo "Built Artifacts/$framework"
