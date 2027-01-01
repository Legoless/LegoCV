#!/bin/bash
# Runs the tests: debug, release, AddressSanitizer and ThreadSanitizer.
# Usage: Scripts/test.sh [debug|release|address|thread]...   (default: all)
#
# The sanitizers check LegoCV's code. They see into OpenCV only if the library in Artifacts/ was
# built with the same -fsanitize option.
set -euo pipefail
cd "$(dirname "$0")/.."

jobs="${JOBS:-8}"
# A test asks for more memory than there is. Without this option a sanitizer stops the process.
export ASAN_OPTIONS="allocator_may_return_null=1:detect_stack_use_after_return=1${ASAN_OPTIONS:+:$ASAN_OPTIONS}"
export TSAN_OPTIONS="allocator_may_return_null=1:halt_on_error=1${TSAN_OPTIONS:+:$TSAN_OPTIONS}"

[ $# -gt 0 ] || set -- debug release address thread
JOBS="$jobs" Tests/check-mat-element.sh
JOBS="$jobs" Tests/check-initializers.sh
for mode in "$@"; do
  echo "== $mode"
  case "$mode" in
    debug) swift test -j "$jobs" ;;
    release) swift test -j "$jobs" --scratch-path .build/release-tests -c release -Xswiftc -enable-testing ;;
    address | thread) swift test -j "$jobs" --scratch-path ".build/$mode" --sanitize "$mode" ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
  esac
done
