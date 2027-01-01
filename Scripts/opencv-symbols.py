"""Give the dependencies in one static OpenCV archive private linker names.

Run on each architecture before combining slices. The unmodified dependency
archives and build tree also serve as the reference for --check.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile


APPLE = sys.platform == "darwin"
NM = ["xcrun", "llvm-nm"] if APPLE else ["llvm-nm"]
PREFIX = b"_legocv" if APPLE else b"legocv_"


def symbols(files, definitions=False):
    """Keep the type and multiplicity, including weak and common symbols."""
    cmd = NM + ["--extern-only", "--no-sort", "--format=posix"]
    if definitions:
        cmd.append("--defined-only")
    result = subprocess.run(cmd + files, capture_output=True)
    if result.returncode:
        sys.exit(result.stderr.decode(errors="replace"))
    for line in result.stdout.splitlines():
        if line and not line.endswith(b":"):  # file and archive member headings
            name, kind, _, _ = line.rsplit(None, 3)
            yield name, kind


def dependencies(build, libraries):
    # Installed archives cover the codecs, HarfBuzz and Protobuf. Some CMake
    # object libraries (notably MLAS) go straight into an OpenCV module.
    inputs = sorted(libraries.glob("*.a"))
    database = (build / "compile_commands.json").read_bytes()
    for entry in json.loads(database):
        output = entry.get("output")
        if not output:  # Older CMake versions omit this field.
            args = entry.get("arguments") or shlex.split(entry["command"])
            output = args[args.index("-o") + 1]
        obj = Path(entry["directory"]) / output
        if (build / "3rdparty") in obj.parents:
            inputs.append(obj)
    if not inputs:
        sys.exit("No bundled dependency inputs found")
    # Header-only libraries such as FlatBuffers have an include tree but no
    # archive. Their public namespace matches the name of the vendored tree.
    scopes = set(re.findall(rb"/3rdparty/([a-zA-Z_]\w*)/include\b", database))
    return inputs, scopes


# Both platforms use the Itanium C++ ABI. Match the declaring namespace,
# including qualified methods, type information, vtables and local statics.
# A library function taking a std::string must still be renamed.
CPP = rb"^_Z(?:T[ISVT]|GV|Thn?\d+_|Tvn?\d+_n?\d+_)?Z?"
SCOPE = re.compile(CPP + rb"N[KrRVO]*(\d+)")
STD = re.compile(CPP + rb"N?[KrRVO]*(?:St|9__gnu_cxx|10__cxxabiv1)")
# std::swap<LibraryType> belongs to the bundled code. In a template argument
# a nested or unqualified user type starts with a length-prefixed identifier.
USER_TYPE = re.compile(rb"(?:N[KrRVO]*|I[PKROVr]*)(?!9__gnu_cxx|10__cxxabiv1|2cv)\d+[a-zA-Z_]")


def spelling(name):
    return name[1:] if APPLE and name.startswith(b"_") else name


def scope(name):
    raw = spelling(name)
    match = SCOPE.match(raw)
    if match:
        return raw[match.end():match.end() + int(match[1])]


def bundled(name):
    raw = spelling(name)
    if raw.startswith((b"DW.ref.", b"__clang_", b"__cxa_", b"opencv_")) or scope(name) == b"cv":
        return False
    return not STD.match(raw) or USER_TYPE.search(raw) is not None


def check(table, names):
    present = {name for name, kind in table}
    old = names & present
    if old:
        sys.exit(f"Unrenamed bundled symbol: {os.fsdecode(min(old))}")
    defined = {name for name, kind in table if kind not in (b"U", b"v", b"w")}
    missing = {PREFIX + name for name in names} - defined
    if missing:
        sys.exit(f"Missing renamed symbol: {os.fsdecode(min(missing))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("libraries", type=Path)
    parser.add_argument("--check", action="store_true", help="audit without modifying the archive")
    args = parser.parse_args()
    build = args.build.resolve()
    inputs, scopes = dependencies(build, args.libraries)
    names = {name for name, _ in symbols(inputs, definitions=True) if bundled(name)}
    before = Counter(symbols([args.archive]))
    # OpenCV itself instantiates templates from its dependencies' headers.
    scopes.update(scope(name) for name in names if not STD.match(spelling(name)))
    scopes.difference_update((None, b"cv"))
    names.update(name for name, kind in before if kind not in (b"U", b"v", b"w") and scope(name) in scopes)
    if not names:
        sys.exit("No bundled symbol definitions found")
    if args.check:
        check(before, names)
        return

    rename = {name: PREFIX + name for name in sorted(names)}
    if set(rename.values()).intersection(name for name, _ in before):
        sys.exit("Bundled symbol prefix collision")
    mapping = build / "bundled-symbols.map"
    mapping.write_bytes(b"".join(k + b" " + v + b"\n" for k, v in rename.items()))
    with tempfile.TemporaryDirectory(dir=args.archive.parent) as tmp:
        output = Path(tmp) / args.archive.name
        subprocess.run([os.environ.get("LLVM_OBJCOPY", "llvm-objcopy"),
                        "--redefine-syms=" + str(mapping), args.archive, output], check=True)
        after = Counter(symbols([output]))
        check(after, names)
        expected = {(rename.get(name, name), kind): count for (name, kind), count in before.items()}
        if after != expected:
            sys.exit("Unexpected change to archive definitions or references")
        output.replace(args.archive)
    print(f"Renamed and verified {len(names)} bundled symbols in {args.archive.name}")


if __name__ == "__main__":
    main()
