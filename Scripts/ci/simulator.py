"""Choose an installed simulator from the output of xcrun simctl list --json."""

import json
import sys


def choose(catalog, platform):
    family = {"iOS": "iPhone", "visionOS": "Apple Vision Pro"}[platform]
    # Identifiers can have a device-specific suffix. Use the actual version.
    available = [r for r in catalog["runtimes"] if r["isAvailable"]]
    available.sort(key=lambda r: tuple(map(int, r["version"].split("."))), reverse=True)
    for runtime in available:
        for device in catalog["devices"].get(runtime["identifier"], []):
            if device["isAvailable"] and device["name"].startswith(family):
                return runtime["version"], device
    raise ValueError(f"No available {family} simulator for {platform}")


if __name__ == "__main__":
    platform = sys.argv[1]
    version, device = choose(json.load(sys.stdin), platform)
    print(f"{device['name']}, {platform} {version}", file=sys.stderr)
    print(f"platform={platform} Simulator,id={device['udid']}")
