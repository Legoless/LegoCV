#!/usr/bin/env bash
# Build the two Linux slices on an arm64 or x86_64 Docker host.
# Usage: JOBS=6 Scripts/build-opencv-linux.sh
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source Scripts/opencv.conf

jobs=${JOBS:-6}
if ! [[ "$jobs" =~ ^([1-9]|1[0-2])$ ]]; then
    echo "JOBS must be between 1 and 12 (total for both architectures)" >&2
    exit 1
fi

mkdir -p local/linux Artifacts
work=$(mktemp -d "$PWD/local/linux/build.XXXXXXXX")
echo "Building OpenCV $OPENCV_VERSION in ${work#"$PWD/"}"
git clone --quiet --depth 1 --branch "$OPENCV_VERSION" \
    "$OPENCV_REPOSITORY" "$work/opencv"
if [[ $(git -C "$work/opencv" rev-parse HEAD) != "$OPENCV_COMMIT" ]]; then
    echo "OpenCV tag $OPENCV_VERSION does not match Scripts/opencv.conf" >&2
    exit 1
fi

# Ubuntu 22.04 has both cross toolchains and GCC 11, the same major version
# as the C++ runtime of RHEL 9 and Amazon Linux 2023, the oldest ones Swift 6.4
# supports. The digest is the multi-architecture index of swift:6.4.4-jammy.
image=swift:6.4.4-jammy@sha256:4249be9d1cdb1bd41d99d0c47c3df8f8bbeb5e89d844ccbe5875c23eb38b43f7
docker run --rm -v "$PWD/Scripts:/scripts:ro" -v "$work:/work" -w /work \
    "$image" bash /scripts/linux/build.sh "$(id -u)" "$(id -g)" "$jobs"

bundle=COpenCV.artifactbundle
if [[ -e Artifacts/$bundle ]]; then
    mv "Artifacts/$bundle" "$work/previous.artifactbundle"
fi
mv "$work/$bundle" Artifacts/
echo "Built Artifacts/$bundle"
