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
# Paths can occur in __const arrays and assembly data as well as __cstring.
# The first string can immediately follow a return instruction (c3 or d6).
path = re.compile(rb"""(?:^|[\0\s=:'"(\x80-\xff]|-I)(/[\w.~+-][^/\0\s"'\\]*/[^\0\s"'\\]*)(?=[\0\s"'\\])""")
for (name, data), obj in zip(members, objects):
    found = version.findall(obj)
    if found != [(platform, minimum)]:
        sys.exit(f"{name}: expected LC_BUILD_VERSION {platform} {minimum}, got {found}")
    for raw in path.findall(data):
        value = raw.decode(errors="surrogateescape")
        if not value.isprintable():
            continue
        # Virtual build prefix and OpenCV's runtime temporary file defaults.
        if value in ("/opencv/build", "/tmp/", "/tmp/__opencv_temp.XXXXXX"):
            continue
        if not value.startswith(("/System/Library/", "/usr/lib/", "/dev/")):
            sys.exit(f"{name}: non-system absolute path {value}")
