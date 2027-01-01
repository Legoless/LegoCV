"""Check deployment targets, private paths and window symbols in a thin archive."""

from pathlib import Path
import re
import subprocess
import sys


archive, sdk, minimum = sys.argv[1:]
platform = {
    "macosx": "MACOS",
    "iphoneos": "IOS",
    "iphonesimulator": "IOSSIMULATOR",
    "xros": "VISIONOS",
    "xrsimulator": "VISIONOSSIMULATOR",
}[sdk]


def inspect(*args):
    return subprocess.check_output(["xcrun", *args, archive], text=True, errors="replace")


# ar -p concatenates the members in table order. Use the sizes from ar -tv
# to keep the offending object's name, including when names are repeated.
contents = memoryview(subprocess.check_output(["xcrun", "ar", "-p", archive]))
members = []
for entry in inspect("ar", "-tv").splitlines():
    fields = entry.split(maxsplit=7)
    size, name = int(fields[2]), fields[7]
    if size > len(contents):
        sys.exit(f"{sdk}: truncated archive member {name}")
    if not name.startswith("__.SYMDEF"):
        members.append((name, contents[:size]))
    contents = contents[size:]

# Count independently so even members with no load commands fail the check.
objects = inspect("otool", "-lv").split("\nLoad command 0\n")[1:]
if contents or not members or len(members) != len(objects):
    sys.exit(f"{sdk}: expected {len(members)} Mach-O objects, inspected {len(objects)}")

version = re.compile(r"cmd LC_BUILD_VERSION\s+cmdsize \d+\s+platform (\w+)\s+minos ([\d.]+)")
root = Path(__file__).resolve().parents[2]
prefixes = (
    bytes(root), bytes((root / "local/apple").resolve()), bytes(Path.home()),
    b"/Users/", b"/Volumes/", b"/home/", b"/private/", b"/tmp/", b"/Applications/",
    b"/Library/Developer/", b"/opt/", b"/usr/local/", b"/var/folders/", b"/var/tmp/",
    b"/buildfarm/", b"/build/", b"/builds/", b"/workspace/", b"/root/", b"/mnt/",
)
private_path = re.compile(b"(?:" + b"|".join(map(re.escape, prefixes)) + rb")[^\0]*")
# OpenCV's runtime defaults and relative CUDA header name contain these prefixes.
allowed = (b"/tmp/", b"/tmp/__opencv_temp.XXXXXX", b"opencv2/core/private/cuda_stubs.hpp",
           b"opencv/modules/core/include/opencv2/core/private/cuda_stubs.hpp")
for (name, data), obj in zip(members, objects):
    found = version.findall(obj)
    if found != [(platform, minimum)]:
        sys.exit(f"{name}: expected LC_BUILD_VERSION {platform} {minimum}, got {found}")
    # A path may follow arbitrary machine code or be embedded in a longer string.
    raw = bytes(data)
    for literal in allowed:
        raw = raw.replace(b"\0" + literal + b"\0", b"\0")
    match = private_path.search(raw)
    if match:
        sys.exit(f"{name}: private path {match.group().decode(errors='replace')}")

if re.search(r"viz3d|highgui|imshow|namedWindow", inspect("nm", "-gj")):
    sys.exit(f"{sdk}: found a window API")
