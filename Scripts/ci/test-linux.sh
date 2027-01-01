#!/bin/bash
# Use the host architecture. No cross-compilation or emulation for the Swift tests.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
mkdir -p local/ci
echo "Linux $(uname -m)"
docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v "$PWD:/package" -w /package -e HOME=/package/local/ci -e JOBS="${JOBS:-4}" \
    "$(Scripts/ci/swift-image.sh)" Scripts/ci/test-swift.sh "$@"
