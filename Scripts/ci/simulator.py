"""Choose an installed simulator from the output of xcrun simctl list --json."""

import json
import sys


def runtime_order(runtime):
    # Prefer the general runtime on ties. Xcode 27.3 rejects the build
    # number of the device-specific iPhone Duo runtime on the hosted image.
    version = runtime["version"]
    general = runtime["identifier"].endswith("-" + version.replace(".", "-"))
    return tuple(map(int, version.split("."))), general


def choose(catalog, platform):
    family = {"iOS": "iPhone", "visionOS": "Apple Vision Pro"}[platform]
    available = (r for r in catalog["runtimes"] if r["isAvailable"])
    for runtime in sorted(available, key=runtime_order, reverse=True):
        for device in catalog["devices"].get(runtime["identifier"], []):
            if device["isAvailable"] and device["name"].startswith(family):
                return runtime["version"], device
    raise ValueError(f"No available {family} simulator for {platform}")


if __name__ == "__main__":
    platform = sys.argv[1]
    version, device = choose(json.load(sys.stdin), platform)
    print(f"{device['name']}, {platform} {version}", file=sys.stderr)
    print(f"platform={platform} Simulator,id={device['udid']}")
