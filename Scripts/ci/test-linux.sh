#!/bin/bash
# Use the host architecture. No cross-compilation or emulation for the Swift tests.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
mkdir -p local/ci
echo "Linux $(uname -m)"
args=(--rm --network none --user "$(id -u):$(id -g)"
      -v "$PWD:/package" -w /package -e HOME=/package/local/ci -e JOBS="${JOBS:-4}")
if [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then
    args+=(-v "$GITHUB_STEP_SUMMARY:/ci-summary" -e GITHUB_STEP_SUMMARY=/ci-summary)
fi
image=$(Scripts/ci/swift-image.sh)
docker run "${args[@]}" "$image" Scripts/ci/test-swift.sh "$@"
