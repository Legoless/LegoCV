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
section = re.compile(r"sectname (\S+)\s+segname (\S+)\s+addr \S+\s+size (0x[\da-f]+)\s+offset (\d+)")
# Look ahead at every possible start so an allowed path cannot consume the next one.
absolute = re.compile(rb"(?:-[ILF]|(?<![\w./+-]))(?=(/[\w.~+-][^/\0\r\n:;=]*/[^\0\s:;=]*))")
# OpenCV's runtime defaults, virtual build directory and relative CUDA header.
allowed = (b"/tmp/", b"/tmp/__opencv_temp.XXXXXX", b"/opencv/build", b"opencv2/core/private/cuda_stubs.hpp",
           b"opencv/modules/core/include/opencv2/core/private/cuda_stubs.hpp")
for (name, data), obj in zip(members, objects):
    found = version.findall(obj)
    if found != [(platform, minimum)]:
        sys.exit(f"{name}: expected LC_BUILD_VERSION {platform} {minimum}, got {found}")
    strings = []
    for sect, segment, size, offset in section.findall(obj):
        if segment == "__DWARF" or sect == "__ustring":
            sys.exit(f"{name}: unexpected {segment},{sect} section in release archive")
        if sect in ("__cstring", "__const", "__data", "__thread_data"):
            strings.append((int(offset), int(size, 16)))
    raw = bytes(data)
    # Known private prefixes can occur anywhere. Exempt only whole literals,
    # including the first string after machine code and repeated literals.
    for match in private_path.finditer(raw):
        start = raw.rfind(b"\0", 0, match.start()) + 1
        for offset, size in strings:
            if start < offset <= match.start() < offset + size:
                start = offset
        if raw[start:match.end()] not in allowed:
            sys.exit(f"{name}: private path {match.group().decode(errors='replace')}")
    # Search for unfamiliar roots in string data, avoiding machine instructions.
    for offset, size in strings:
        for path in absolute.findall(raw[offset:offset + size]):
            if path in allowed or path.startswith((b"/System/Library/", b"/usr/lib/", b"/dev/")):
                continue
            value = path.decode(errors="surrogateescape")
            if value.isprintable():
                sys.exit(f"{name}: non-system absolute path {value}")

names = inspect("nm", "-gj")
if re.search(r"viz3d|highgui|imshow|namedWindow", names):
    sys.exit(f"{sdk}: found a window API")

# We bundle zlib. A framework re-exporting the SDK copy must not hide a
# missing provider. After rewriting, no reference may use an SDK zlib name.
sysroot = subprocess.check_output(["xcrun", "--sdk", sdk, "--show-sdk-path"], text=True).strip()
zlib = subprocess.check_output(["xcrun", "llvm-nm", "--arch=all", "-gjU", Path(sysroot) / "usr/lib/libz.tbd"],
                               text=True).split()
if "_crc32" not in zlib:
    sys.exit(f"{sdk}: could not read SDK zlib exports")
unprefixed = set(names.splitlines()).intersection(zlib)
if unprefixed:
    sys.exit(f"{sdk}: unprefixed zlib symbol: {min(unprefixed)}")
