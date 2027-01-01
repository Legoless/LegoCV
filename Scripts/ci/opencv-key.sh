#!/bin/bash
# Print one exact key for the complete XCFramework or the two-architecture bundle.
set -euo pipefail
cd "$(dirname "$0")/../.."

inputs() {
    # Include the paths as well as the contents of the build scripts, hooks and notice collector.
    git ls-files -z -- Scripts/opencv.conf Scripts/opencv-notices.py 'Scripts/build-opencv-*.sh' \
        Scripts/apple Scripts/linux Scripts/ci/opencv-key.sh Scripts/ci/swift-image.sh |
        xargs -0 shasum -a 256
    case "$(uname -s)" in
        Darwin)
            xcodebuild -version
            xcrun clang --version
            cmake --version
            ninja --version
            ;;
        Linux)
            image=$(Scripts/ci/swift-image.sh)
            echo "$image"
            # The image pins Swift and the installed packages. Also key the native and
            # cross compilers and other packages that linux/build.sh gets from Ubuntu.
            docker run --rm "$image" bash -euo pipefail -c '
                swift --version
                apt-get -qq update >&2
                apt-get -s install --no-install-recommends cmake ninja-build nasm g++ g++-aarch64-linux-gnu |
                    grep "^Inst " | LC_ALL=C sort
            '
            ;;
        *) echo "Unsupported OpenCV build host" >&2; exit 1 ;;
    esac
}

digest=$(inputs | tee /dev/stderr | shasum -a 256 | cut -d ' ' -f 1)
echo "opencv-$(uname -s)-$(uname -m)-$digest"
