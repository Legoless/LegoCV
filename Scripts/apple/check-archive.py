"""Verify the deployment target and string literals of every thin archive member."""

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
objects = inspect("otool", "-lv", "-s", "__TEXT", "__cstring").split("\nLoad command 0\n")[1:]
if not members or len(members) != len(objects):
    sys.exit(f"{sdk}: expected {len(members)} Mach-O objects, inspected {len(objects)}")

version = re.compile(r"cmd LC_BUILD_VERSION\s+cmdsize \d+\s+platform (\w+)\s+minos ([\d.]+)")
# Read actual C strings here. Raw machine code can also contain printable slashes.
literal = re.compile(r"^[0-9a-f]{16}  (.*)$", re.M)
path = re.compile(r"""(?:^|[\s=:'"(])(/[^/\\\s"']+/[^\\\s"']*)""")
for name, obj in zip(members, objects):
    found = version.findall(obj)
    if found != [(platform, minimum)]:
        sys.exit(f"{name}: expected LC_BUILD_VERSION {platform} {minimum}, got {found}")
    for text in literal.findall(obj):
        for value in path.findall(text):
            # Virtual build prefix and OpenCV's runtime temporary file defaults.
            if value in ("/opencv/build", "/tmp/", "/tmp/__opencv_temp.XXXXXX"):
                continue
            if not value.startswith(("/System/Library/", "/usr/lib/", "/dev/")):
                sys.exit(f"{name}: found a non-system absolute path in a string literal")
