#!/bin/bash
# Requires Xcode, CMake and Ninja. Run with --macos-only for a local SwiftPM build.
# Both modes replace Artifacts/COpenCV.xcframework. JOBS sets the total job limit.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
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

work="$PWD/local/apple"
mkdir -p "$work" Artifacts
src="$work/opencv"
if [[ ! -d "$src" ]]; then
    git clone --depth 1 --branch "$OPENCV_VERSION" --single-branch "$OPENCV_REPOSITORY" "$src"
fi
# OpenCV creates .cache/ during configuration. Other ignored files can change
# the sources picked up by its recursive globs.
changes=$(git -C "$src" status --porcelain --ignored --untracked-files=all | sed '/^!! \.cache\//d')
if [[ $(git -C "$src" rev-parse HEAD) != "$OPENCV_COMMIT" ||
      $(git -C "$src" rev-parse "refs/tags/$OPENCV_VERSION^{commit}") != "$OPENCV_COMMIT" ||
      -n $changes ]]; then
    echo "Expected a clean checkout of OpenCV $OPENCV_VERSION at $OPENCV_COMMIT in local/apple/opencv" >&2
    if [[ -n $changes ]]; then printf '%s\n' "$changes" >&2; fi
    exit 1
fi

echo "OpenCV $OPENCV_VERSION ($OPENCV_COMMIT), $jobs jobs"
framework=COpenCV.xcframework
stage=$(mktemp -d "$work/stage.XXXXXXXX")
output=
installed=0
cleanup_stage() {
    trap '' INT TERM HUP
    trap - EXIT
    if [[ -n $output ]]; then
        # A relative symlink can be dangling while it is in the staging folder.
        if [[ $installed == 0 && ( -e "$output/previous" || -L "$output/previous" ) ]]; then
            rm -rf "Artifacts/$framework"
            mv "$output/previous" "Artifacts/$framework" || return 1
        fi
        rm -rf "$output"
    fi
    rm -rf "$stage"
}
trap cleanup_stage EXIT
trap 'cleanup_stage; exit 130' INT
trap 'cleanup_stage; exit 143' TERM
trap 'cleanup_stage; exit 129' HUP

inputs=()
notice_inputs=(--source "$src")
for sdk in "${sdks[@]}"; do
    # Generic Xcode destinations request both architectures on both simulators.
    case "$sdk" in
        macosx|iphonesimulator|xrsimulator) archs=(arm64 x86_64) ;;
        *) archs=(arm64) ;;
    esac

    # Keep the whole build in the terminal's foreground job.
    for arch in "${archs[@]}"; do
        log="$work/$sdk-$arch.log"
        echo "Building $sdk $arch ($jobs jobs), see local/apple/$sdk-$arch.log"
        nice Scripts/apple/build-arch.sh "$sdk" "$arch" "$jobs" "$stage/$sdk-$arch" > "$log" 2>&1 || {
            status=$?
            tail -n 50 "$log" >&2 || true
            exit "$status"
        }
        grep -E '^-- +(Configuration|Built as dynamic libs\?|3rdparty dependencies|To be built|Disabled|Applications|JPEG|PNG|SIMD Support( Request)?|AVFoundation|Intel IPP|Lapack):' \
            "$log" || { echo "No OpenCV configuration found in $log" >&2; exit 1; }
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

# Keep both renames on the destination volume even when local/ is a symlink.
output=$(mktemp -d "$PWD/Artifacts/.opencv.XXXXXXXX")
xcodebuild -create-xcframework "${inputs[@]}" -output "$output/$framework"
# Xcode emits the same slices in a different order between invocations.
xcrun python3 - "$output/$framework/Info.plist" <<'PY'
import plistlib
import sys
from pathlib import Path

path = Path(sys.argv[1])
plist = plistlib.loads(path.read_bytes())
plist["AvailableLibraries"].sort(key=lambda entry: entry["LibraryIdentifier"])
path.write_bytes(plistlib.dumps(plist))
PY

# OpenCV's licenses component omits its own notices, libwebp and vendored MLAS.
licenses="$output/$framework/Licenses"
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
LegoCV prefixes the linker names of bundled dependencies.
This software is based in part on the work of the Independent JPEG Group.
EOF
# Some third-party notices appear only in the source files OpenCV compiled.
nice xcrun python3 Scripts/opencv-notices.py "${notice_inputs[@]}" \
    --output "$licenses/OpenCV-source-notices.txt"

if [[ -e Artifacts/$framework || -L Artifacts/$framework ]]; then
    mv "Artifacts/$framework" "$output/previous"
fi
mv "$output/$framework" "Artifacts/$framework"
installed=1
echo "Built Artifacts/$framework"
