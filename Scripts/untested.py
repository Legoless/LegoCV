#!/usr/bin/env python3
"""List uncalled public functions and initializers in generated Swift modules."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Scripts/generate"))
from lcvgen.source import Pin

GENERATED = ROOT / "Sources/LegoCV/Generated"
# LLVM's first region starts at the body's opening brace, which can be several
# lines below the name. Match declarations, not closures or default arguments.
DECLARATION = re.compile(r"^ +public (?:\w+ )*(?:func [`\w]+|init)\([^{}]*?\{", re.MULTILINE)


def report(module, counts, directory=GENERATED):
    total = missed = 0
    for path in sorted(directory.glob(f"{module.capitalize()}[A-Z]*.swift")):
        source = path.read_text()
        for match in DECLARATION.finditer(source):
            start = source.count("\n", 0, match.start()) + 1
            body = start + match.group().count("\n")
            key = path, body
            if key not in counts:
                sys.exit(f"No coverage record for {path.name}:{start}. Regenerate the report.")
            total += 1
            if not counts[key]:
                missed += 1
                signature = " ".join(match.group()[:-1].split())
                print(f"{path.name}:{start}: {signature}")
    if not total:
        sys.exit(f"No generated functions found for {module}")
    print(f"{module}: {missed} untested of {total}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", nargs="+", metavar="MODULE", type=str.lower,
                        choices=Pin().modules)
    parser.add_argument("--coverage", type=Path, help="Reuse a matching llvm-cov export JSON file")
    args = parser.parse_args()
    if not args.coverage:
        subprocess.run(["swift", "test", "--enable-code-coverage", "-j", os.getenv("JOBS", "8")],
                       cwd=ROOT, stdout=sys.stderr, check=True)
        # SwiftPM runs llvm-cov export on the instrumented test binary.
        args.coverage = Path(subprocess.check_output(
            ["swift", "test", "--show-codecov-path"], cwd=ROOT, text=True).strip())
    counts = {}
    for data in json.loads(args.coverage.read_text())["data"]:
        for function in data["functions"]:
            key = Path(function["filenames"][0]), function["regions"][0][0]
            counts[key] = counts.get(key, 0) + function["count"]
    for module in args.modules:
        report(module, counts)


if __name__ == "__main__":
    main()
