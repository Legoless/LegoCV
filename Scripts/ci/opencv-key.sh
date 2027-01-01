#!/bin/bash
# Print one exact key only after validating every input to the OpenCV build.
set -euo pipefail
umask 077
here=$(dirname "$0") || exit 1
cd "$here/../.." || exit 1
system=$(uname -s) || exit 1
arch=$(uname -m) || exit 1
[[ -n $system && -n $arch ]] || exit 1
mkdir -p local/ci || exit 1
inputs=$(mktemp "$PWD/local/ci/opencv-inputs.XXXXXXXX") || exit 1
trap 'rm -f "$inputs"' EXIT

# Include new build helpers by default. Keep checks, docs and generated
# bindings independent of the two OpenCV artifacts.
git ls-files --error-unmatch -z -- Scripts ':!Scripts/ci' ':!Scripts/generate' \
    ':!Scripts/tests' ':!Scripts/*.md' ':!Scripts/test.sh' ':!Scripts/*/Smoke.*' \
    ':!Scripts/apple/test-package.sh' ':!Scripts/linux/test.sh' |
    xargs -0 shasum -a 256 > "$inputs" || exit 1
[[ -s $inputs ]] || exit 1
# Of the CI files, only these determine how we identify the toolchain.
shasum -a 256 Scripts/ci/opencv-key.sh Scripts/ci/swift-image.sh Scripts/ci/linux-packages.py \
    >> "$inputs" || exit 1

version() {
    local output
    output=$("$@") || return 1
    [[ -n $output ]] || return 1
    printf '%s\n' "$output"
}

case "$system" in
    Darwin)
        version xcodebuild -version >> "$inputs" || exit 1
        version xcrun clang --version | sed '/^InstalledDir:/d' >> "$inputs" || exit 1
        version cmake --version >> "$inputs" || exit 1
        version ninja --version >> "$inputs" || exit 1
        # libjpeg-turbo honors ASM_NASM first, then CMake tries NASM and Yasm.
        if [[ -n ${ASM_NASM:-} ]]; then
            version "$ASM_NASM" -v >> "$inputs" || exit 1
        elif command -v nasm >/dev/null; then
            version nasm -v >> "$inputs" || exit 1
        elif command -v yasm >/dev/null; then
            version yasm --version >> "$inputs" || exit 1
        else
            echo "ASM_NASM=none" >> "$inputs" || exit 1
        fi
        ;;
    Linux)
        image=$(Scripts/ci/swift-image.sh) || exit 1
        [[ -n $image ]] || exit 1
        echo "$image" >> "$inputs" || exit 1
        # The digest covers preinstalled tools. A cache miss checks this plan
        # against the packages configured by the real build before saving.
        docker run --rm "$image" bash -eu -c '
            host=$(uname -m) || exit 1
            case "$host" in
                aarch64) cross=g++-x86-64-linux-gnu ;;
                x86_64) cross=g++-aarch64-linux-gnu ;;
                *) exit 1 ;;
            esac
            apt-get -qq -o APT::Update::Error-Mode=any update >&2 || exit 1
            apt-get -s install --no-install-recommends cmake ninja-build nasm g++ "$cross"
        ' | python3 Scripts/ci/linux-packages.py > local/ci/linux-packages.txt || exit 1
        cat local/ci/linux-packages.txt >> "$inputs" || exit 1
        ;;
    *) echo "Unsupported OpenCV build host" >&2; exit 1 ;;
esac
cat "$inputs" >&2 || exit 1
hash=$(shasum -a 256 < "$inputs") || exit 1
digest=${hash%% *}
[[ $digest =~ ^[0-9a-f]{64}$ ]] || exit 1
echo "opencv-$system-$arch-$digest"
