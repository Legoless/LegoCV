"""Fingerprint apt's plan and verify the build actually configured those versions."""

import argparse
from pathlib import Path
import re
import sys


def packages(lines, installed):
    # apt includes the old version on upgrades. dpkg may qualify a name with
    # the native architecture. The build hosts and image are already in the key.
    prefix = "Setting up " if installed else "Inst "
    versions = []
    for line in lines:
        if not line.startswith(prefix):
            continue
        match = re.match(r"([^ :]+)(?::\S+)? (?:\[[^]]+\] )?\(([^ )]+)[ )]", line[len(prefix):])
        if not match:
            sys.exit(f"Unrecognized package record: {line.rstrip()}")
        versions.append("=".join(match.groups()))
    if not versions:
        sys.exit("No Linux package versions found")
    return sorted(versions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    versions = packages(sys.stdin, installed=args.verify is not None)
    if args.verify:
        if versions != args.verify.read_text().splitlines():
            sys.exit("Linux packages changed between cache lookup and installation. Refusing to cache.")
    else:
        print(*versions, sep="\n")
