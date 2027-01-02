#!/bin/bash
# Run in the package root on macOS, or inside the Swift container on Linux.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
mkdir -p local/ci
swift --version

if (( $# == 0 )); then set -- debug release address; fi
for mode in "$@"; do
    echo "== $mode"
    args=(-j "${JOBS:-3}" --scratch-path "local/ci/build-$mode"
          -Xswiftc -warnings-as-errors -Xcc -Werror -Xcxx -Werror)
    case "$mode" in
        debug)
            if [[ ! -f Tests/check-mat-element.sh ]]; then
                echo "Missing Tests/check-mat-element.sh" >&2
                exit 1
            fi
            if [[ -f Scripts/generate/generate.py && ! -f Tests/check-client.sh ]]; then
                echo "Generated bindings require Tests/check-client.sh" >&2
                exit 1
            fi
            for check in Tests/check-*.sh; do
                "$check"
            done
            ;;
        release) args+=(-c release -Xswiftc -enable-testing) ;;
        address)
            args+=(--sanitize address)
            # Let the deliberate out-of-memory test reach OpenCV.
            export ASAN_OPTIONS="allocator_may_return_null=1:detect_stack_use_after_return=1${ASAN_OPTIONS:+:$ASAN_OPTIONS}"
            ;;
        *) echo "Usage: $0 [debug|release|address]..." >&2; exit 2 ;;
    esac

    # List builds the tests. Run exactly that binary, including all memory tests under ASan.
    results=$(mktemp -d "$PWD/local/ci/$mode.XXXXXXXX")
    swift test "${args[@]}" list > "$results/tests.txt"
    if [[ $mode == address && $(uname -s) == Linux ]]; then
        # Swift 6.4.4's empty Linux XCTest process leaks its suite. The package uses
        # Swift Testing. Keep discovery unfiltered so any missing XCTest still fails.
        args+=(--disable-xctest)
    fi
    swift test "${args[@]}" --skip-build --no-parallel --xunit-output "$results/results.xml" \
        --event-stream-output-path "$results/events.jsonl" 2>&1 | tee "$results/run.log"
    python3 Scripts/ci/check_results.py swift "$results" --configuration "$mode"
done
