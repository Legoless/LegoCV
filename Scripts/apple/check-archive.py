"""Verify the deployment target and string literals of every thin archive member."""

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


# Count independently so even members with no load commands fail the check.
members = [name for name in inspect("ar", "-t").splitlines() if not name.startswith("__.SYMDEF")]
objects = inspect("otool", "-lv").split("\nLoad command 0\n")[1:]
if not members or len(members) != len(objects):
    sys.exit(f"{sdk}: expected {len(members)} Mach-O objects, inspected {len(objects)}")

version = re.compile(r"cmd LC_BUILD_VERSION\s+cmdsize \d+\s+platform (\w+)\s+minos ([\d.]+)")
for name, obj in zip(members, objects):
    found = version.findall(obj)
    if found != [(platform, minimum)]:
        sys.exit(f"{name}: expected LC_BUILD_VERSION {platform} {minimum}, got {found}")

# Paths can occur in __const arrays and assembly data as well as __cstring.
# Require text boundaries: machine instructions can also contain slashes.
path = re.compile(rb"""(?:^|[\0\s=:'"(]|-I)(/[\w.~+-][^/\0\s"'\\]*/[^\0\s"'\\]*)(?=[\0\s"'\\])""")
for raw in path.findall(Path(archive).read_bytes()):
    value = raw.decode(errors="surrogateescape")
    if not value.isprintable():
        continue
    # Virtual build prefix and OpenCV's runtime temporary file defaults.
    if value in ("/opencv/build", "/tmp/", "/tmp/__opencv_temp.XXXXXX"):
        continue
    if not value.startswith(("/System/Library/", "/usr/lib/", "/dev/")):
        sys.exit(f"{sdk}: found a non-system absolute path in the archive")
