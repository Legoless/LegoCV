"""Prefix private definitions and their callers in one static OpenCV archive.

Each architecture is self-contained. Verification needs only the finished
archive, including for header-only libraries and embedded assembly objects.
"""

import argparse
from collections import Counter
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


APPLE = sys.platform == "darwin"
NM = ["xcrun", "llvm-nm"] if APPLE else ["llvm-nm"]
CXXFILT = ["xcrun", "llvm-cxxfilt", "-n"] if APPLE else ["c++filt", "-n"]
PREFIX = b"_legocv" if APPLE else b"legocv_"
UNDEFINED = {b"U", b"v", b"w"}


def symbols(archive, arch=None):
    """Keep the type and multiplicity, including weak and common symbols."""
    options = ["--arch=" + arch] if arch else []
    result = subprocess.run(NM + ["-g", "--no-sort", "--format=posix", *options, archive], capture_output=True)
    if result.returncode:
        sys.exit(result.stderr.decode(errors="replace"))
    for line in result.stdout.splitlines():
        if line and not line.endswith(b":"):  # archive member headings
            name, kind, _, _ = line.rsplit(None, 3)
            yield name, kind


# These OpenCV tables and the threading bridge have C linkage. The public
# soft-float and image conversion headers also declare global C++ functions.
CV_C = {b"icv8x32fSqrTab", b"icv8x32fTab_cv", b"icvSaturate8u_cv", b"opencv_dnn_mlas_max_threads"}
CV_GLOBAL = tuple(b"_Z%d%s" % (len(s), s) for s in (
    b"cvCeil", b"cvFloor", b"cvRound", b"cvRound64", b"cvTrunc",
    b"MatToCGImage", b"CGImageToMat", b"MatToUIImage", b"UIImageToMat", b"MatToNSImage", b"NSImageToMat",
))
OBJC = re.compile(rb"OBJC_(?:META)?CLASS_\$_CaptureDelegate|OBJC_IVAR_\$_CaptureDelegate\..+|"
                  rb"_OBJC_(?:LABEL_)?PROTOCOL_\$_(?:AVCaptureVideoDataOutputSampleBufferDelegate|NSObject)")
COMPILER = (b"DW.ref.", b"__clang_", b"__cxa_", b"__block_descriptor_", b"__copy_helper_block_", b"__destroy_helper_block_")

# Both platforms use the Itanium ABI. Look only at the declaring scope here:
# a vendor function can take cv::Mat, and a public cv function can take other
# types. Account for RTTI, TLS wrappers, thunks, guards and local statics.
OFFSET = rb"(?:hn?\d+_|vn?\d+_n?\d+_)"
OWNER = re.compile(rb"^_Z(?:T[ISVTHWC]|G[VR]|Tc?" + OFFSET + rb"(?:" + OFFSET + rb")?)?[ZPKV]*N?[KrRVO]*")
# The public MatShape and DictValue templates also instantiate inside the DNN
# importers. IN starts their argument list with a nested (qualified) type.
BUNDLED_ARGUMENT = re.compile(rb"IN(?:11flatbuffers|6google8protobuf)")

# For a standard-library template, check *all* its arguments with the native
# demangler. Keep qualified members of std, cv and their runtime helpers.
# An unrecognized type makes the instantiation private, even inside std.
DECORATION = re.compile(
    rb"^(?:(?:typeinfo(?: name)?|guard variable|vtable|VTT|construction vtable) for |(?:non-)?virtual thunk to )"
    rb"|\[abi:[^]]+\]|-in-|\{lambda(?=\()")
WORD = re.compile(rb"(?<![\w:~'])[a-zA-Z_]\w*")
STANDARD = set(b"""
    std cv cvflann __gnu_cxx __cxxabiv1 __mbstate_t pollfd
    void bool char signed unsigned short int long float double wchar_t char8_t char16_t char32_t
    __int128 __float128 const volatile restrict auto true false nullptr decltype noexcept
    __and_ is_move_assignable is_move_constructible operator new delete
""".split())


def classify(names):
    opencv, runtime, templates = set(), set(), []
    for name in sorted(names):
        raw = name[1:] if APPLE and name.startswith(b"_") else name
        match = OWNER.match(raw)
        if raw in CV_C or raw.startswith(CV_GLOBAL) or OBJC.fullmatch(raw):
            opencv.add(name)
        elif raw.startswith(COMPILER):
            runtime.add(name)
        elif match:
            owner = raw[match.end():]
            if owner.startswith((b"2cv", b"7cvflann")):
                if not BUNDLED_ARGUMENT.search(owner):
                    opencv.add(name)
            elif (owner.startswith((b"St", b"Sa", b"Sb", b"Si", b"So", b"Ss", b"Sd", b"9__gnu_cxx", b"10__cxxabiv1"))
                  or raw.startswith((b"_ZTI", b"_ZTS", b"_Zn", b"_Zdl", b"_Zda"))):
                templates.append((name, raw))
    if templates:
        data = b"".join(raw + b"\n" for _, raw in templates)
        decoded = subprocess.check_output(CXXFILT, input=data).splitlines()
        if len(decoded) != len(templates):
            sys.exit("Unexpected C++ demangler output")
        for (name, raw), text in zip(templates, decoded):
            words = WORD.findall(DECORATION.sub(b" ", text))
            if text != raw and all(word in STANDARD for word in words):
                runtime.add(name)
    return opencv, runtime


def private_names(table):
    defined = {name for name, kind in table if kind not in UNDEFINED}
    if not defined:
        sys.exit("Archive has no external definitions")
    imports = {name for name, _ in table} - defined
    opencv, runtime = classify(defined | imports)
    for name in sorted(imports):
        if PREFIX + name in defined:
            sys.exit(f"Unrenamed reference: {os.fsdecode(name)}")
        # A dropped importer can leave only unresolved cv:: calls. Plain C
        # imports without a private counterpart can come from the system SDK.
        if (name.startswith(PREFIX) or name in opencv or
                (name.startswith(b"__Z" if APPLE else b"_Z") and name not in runtime)):
            sys.exit(f"Missing definition: {os.fsdecode(name)}")
    return {name for name in defined - opencv - runtime if not name.startswith(PREFIX)}


def verify(table):
    old = private_names(table)
    if old:
        sys.exit(f"Unrenamed bundled symbol: {os.fsdecode(min(old))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("build", type=Path, nargs="?", help="map directory (default: beside the archive)")
    # Older callers supplied the installed library directory as well.
    parser.add_argument("libraries", nargs="?", help=argparse.SUPPRESS)
    parser.add_argument("--check", action="store_true", help="audit without modifying the archive")
    args = parser.parse_args()
    # On a universal library llvm-nm defaults to the host architecture.
    archs = subprocess.check_output(["xcrun", "lipo", "-archs", args.archive], text=True).split() if APPLE else [None]
    if args.check:
        for arch in archs:
            verify(Counter(symbols(args.archive, arch)))
        return
    if len(archs) != 1:
        sys.exit("Rename each architecture before combining archives")

    before = Counter(symbols(args.archive))
    rename = {name: PREFIX + name for name in sorted(private_names(before))}
    if set(rename.values()).intersection(name for name, _ in before):
        sys.exit("Bundled symbol prefix collision")
    if not rename:
        sys.exit("No private definitions to rename")
    build = args.build or args.archive.parent
    with tempfile.TemporaryDirectory(dir=build) as maps, tempfile.TemporaryDirectory(dir=args.archive.parent) as tmp:
        mapping = Path(maps) / "bundled-symbols.map"
        mapping.write_bytes(b"".join(k + b" " + v + b"\n" for k, v in rename.items()))
        output = Path(tmp) / args.archive.name
        subprocess.run([os.environ.get("LLVM_OBJCOPY", "llvm-objcopy"),
                        "--redefine-syms=" + str(mapping), args.archive, output], check=True)
        after = Counter(symbols(output))
        verify(after)
        expected = {(rename.get(name, name), kind): count for (name, kind), count in before.items()}
        if after != expected:
            sys.exit("Unexpected change to archive definitions or references")
        output.replace(args.archive)
        mapping.replace(build / mapping.name)
    print(f"Renamed and verified {len(rename)} private symbols in {args.archive.name}")


if __name__ == "__main__":
    main()
