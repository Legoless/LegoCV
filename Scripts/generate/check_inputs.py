"""Run one instrumented package with two output fills and with isolated padded inputs."""

from collections import Counter
import os
from pathlib import Path
import re
import signal
import subprocess
import sys


def trace(lines):
    """Match calls within each Swift test. Suites and tests can run in a different order."""
    suite = test = ""
    counts, calls = Counter(), {}
    for line in lines:
        if line.startswith("LCV-CALL "):
            _, serial, function = line.split()
            key = (suite + " " + test, function)
            calls[int(serial)] = (*key, counts[key])
            counts[key] += 1
        elif match := re.search(r"(Suite|Test) (.+) started\.$", line):
            if match[1] == "Suite":
                suite, test = match[2], ""
            else:
                test = match[2]  # Includes the argument values of parameterized cases.
    return calls


def matrices(path, calls):
    outputs = {}
    with path.open("rb") as stream:
        while header := stream.readline():
            serial, argument, position, *layout, size = header.decode().split()
            test, function, index = calls[int(serial)]
            key = (test, function, index, argument, position)
            data = stream.read(int(size))
            if len(data) != int(size) or key in outputs:
                raise ValueError(f"incomplete or duplicate output of {function}.{argument}")
            outputs[key] = (layout, data)
    if not outputs:
        raise ValueError("the test binary recorded no outputs")
    return outputs


def differences(first, second):
    return {f"{key[1]}.{key[3]}" for key in first.keys() | second.keys() if first.get(key) != second.get(key)}


def compare(first, second, padded):
    changed = differences(first, second)
    strided = differences(first, padded)
    print(f"Compared {len(first)} matrix results.")
    for name in sorted(changed):
        print(f"  output differs between fills: {name}")
    for name in sorted(strided):
        print(f"  output differs with padded inputs: {name}")
    return bool(changed or strided)


def execute(args, folder, log, env):
    # SwiftPM and its compiler processes must finish before the shell removes the package.
    with log.open("wb") as stream, subprocess.Popen(args, cwd=folder, env=env, stdout=stream,
                                                     stderr=subprocess.STDOUT, start_new_session=True) as process:
        try:
            return process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            sys.exit(130)


def run(folder, mode, pattern, padded=False):
    path = folder / f"{mode}.bin"
    env = dict(os.environ, SWIFT_DETERMINISTIC_HASHING="1", LCV_OUTPUT_FILL=str(pattern), LCV_OUTPUT_FILE=str(path))
    env.pop("LCV_PAD_INPUTS", None)
    if padded:
        env["LCV_PAD_INPUTS"] = "1"
    log = folder / f"{mode}.log"
    args = ["swift", "test", "--no-parallel", "-j", env.get("JOBS", "8"), "-Xcc", "-DLCV_CHECK_INPUTS=1"]
    status = execute(args, folder, log, env)
    issues, changed = {}, set()
    last, count = "", 0
    lines = log.read_text(errors="replace").splitlines()
    for line in lines:
        if "Test " in line and line.endswith(" started."):
            last = ""
        if line.startswith("LCV-INPUT "):
            _, fn, arg = line.split()
            changed.add(f"{fn}.{arg}")
        elif line.startswith("LCV-CALL "):
            last = line.split()[2]
        elif "recorded an issue" in line:
            issues.setdefault(last or line.split(" recorded")[0], line.split(" at ")[-1][:160])
        elif match := re.search(r"Test run with (\d+) tests? in ", line):
            count = int(match[1])
    print(f"{mode}: {count} tests", flush=True)
    for name in sorted(changed):
        print(f"  input changed: {name}")
    for name, message in sorted(issues.items()):
        print(f"  {name}: {message}")
    if not count or (status and not issues):
        print("\n".join(lines[-16:]), file=sys.stderr)
    if not count or not path.is_file():
        sys.exit(f"{mode} did not finish recording")
    calls = trace(lines)
    return count, bool(status or changed or issues), {fn for _, fn, _ in calls.values()}, matrices(path, calls)


def main(folder):
    results = [run(folder, "fill-35", 0x35), run(folder, "fill-a5", 0xA5), run(folder, "padded", 0x35, True)]
    failed = compare(*(r[3] for r in results))
    checked = set((folder / "checked-functions.txt").read_text().splitlines())
    missing = checked.difference(*(r[2] for r in results))
    print(f"{len(missing)} of {len(checked)} checked public functions were not called:")
    for name in sorted(missing):
        print(f"  {name}")
    if len({r[0] for r in results}) != 1:
        sys.exit("The runs did not execute the same number of tests")
    if failed or any(r[1] for r in results):
        sys.exit("Matrix checks failed")
    print("Inputs unchanged, padded inputs passed, outputs byte-identical.")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
