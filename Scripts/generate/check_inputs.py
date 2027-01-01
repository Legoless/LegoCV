"""Run one instrumented package with two output fills and with isolated padded inputs."""

from collections import Counter, defaultdict
import os
from pathlib import Path
import re
import subprocess
import sys


def matrices(path):
    # Test order can change between processes. Keep every occurrence, the position
    # within each tuple or vector, the type, dimensions and the exact pixel bytes.
    outputs = defaultdict(Counter)
    with path.open("rb") as stream:
        while header := stream.readline():
            function, argument, *layout, size = header.decode().split()
            data = stream.read(int(size))
            if len(data) != int(size):
                raise ValueError(f"incomplete output of {function}.{argument}")
            outputs[function, argument][tuple(layout), data] += 1
    if not outputs:
        raise ValueError("the test binary recorded no outputs")
    return outputs


def differences(first, second):
    return {f"{fn}.{arg}" for fn, arg in first.keys() | second.keys() if first[fn, arg] != second[fn, arg]}


def run(folder, mode, **settings):
    env = dict(os.environ, SWIFT_DETERMINISTIC_HASHING="1")
    for option in ("LCV_OUTPUT_FILE", "LCV_OUTPUT_FILL", "LCV_PAD_INPUTS"):
        env.pop(option, None)
    env.update(settings)
    log = folder / f"{mode}.log"
    args = ["swift", "test", "--no-parallel", "-j", env.get("JOBS", "8"), "-Xcxx", "-DLCV_CHECK_INPUTS=1"]
    with log.open("wb") as stream:
        result = subprocess.run(args, cwd=folder, env=env, stdout=stream, stderr=subprocess.STDOUT)
    calls, changed = {}, set()
    last, count = "", 0
    text = log.read_text(errors="replace")
    for line in text.splitlines():
        if "Test " in line and line.endswith(" started."):
            last = ""
        if line.startswith("LCV-INPUT "):
            _, fn, arg = line.split()
            changed.add(f"{fn}.{arg}")
        elif line.startswith("LCV-CALL "):
            last = line.split()[1]
        elif "recorded an issue" in line:
            calls.setdefault(last or line.split(" recorded")[0], line.split(" at ")[-1][:160])
        elif match := re.search(r"Test run with (\d+) tests? in ", line):
            count = int(match[1])
    print(f"{mode}: {count} tests", flush=True)
    for name in sorted(changed):
        print(f"  input changed: {name}")
    for name, message in sorted(calls.items()):
        print(f"  {name}: {message}")
    if not count or (result.returncode and not calls):
        print("\n".join(text.splitlines()[-16:]), file=sys.stderr)
    return count, bool(result.returncode or changed or calls or not count)


def main(folder):
    results, paths = [], []
    for pattern in (0x35, 0xA5):
        path = folder / f"fill-{pattern}.bin"
        paths.append(path)
        results.append(run(folder, f"fill-{pattern:02x}", LCV_OUTPUT_FILL=str(pattern), LCV_OUTPUT_FILE=str(path)))
    results.append(run(folder, "padded", LCV_PAD_INPUTS="1"))
    if not all(path.exists() for path in paths):
        sys.exit("The instrumented package did not record both output files")
    first, second = (matrices(path) for path in paths)
    changed = differences(first, second)
    print(f"Compared {sum(sum(group.values()) for group in first.values())} matrix results.")
    for name in sorted(changed):
        print(f"  output differs between fills: {name}")
    if len({n for n, _ in results}) != 1:
        sys.exit("The runs did not execute the same number of tests")
    if changed or any(failed for _, failed in results):
        sys.exit("Matrix checks failed")
    print("Inputs unchanged, padded inputs passed, outputs byte-identical.")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
