#!/usr/bin/env python3
"""Collect the licence notices inside the OpenCV sources that a build compiled.

OpenCV ships adapted third-party code whose notices exist only in its source
files. This script gathers them into one text file to ship with the binary.

Usage:
  Scripts/opencv-notices.py --source OPENCV_SOURCE_DIR
      --compile-commands BUILD_DIR/compile_commands.json [--compile-commands ...]
      [--sources LIST_FILE ...] [--headers INSTALLED_INCLUDE_DIR ...]
      [--require NAME ...] --output OpenCV-source-notices.txt

  --source            The OpenCV source tree that was built. Reported paths are
                      relative to it, so no build-machine path reaches the output.
  --compile-commands  A compilation database (CMake's
                      CMAKE_EXPORT_COMPILE_COMMANDS, or `ninja -t compdb`).
                      Repeat it for each architecture or slice; the union is used.
                      Entries outside --source and non-source files are ignored.
  --sources           A text file with one compiled source path per line, as an
                      alternative or addition to --compile-commands.
  --headers           An installed include directory. Every file in it is read.
  --require           Another name that must appear in the output whenever it
                      appears in a scanned file. The built-in list is below.
  --output            The text file to write.

Every OpenCV header that a compiled file includes, directly or through other
headers, is read as well. Includes are resolved with the -I/-isystem/-iquote
paths of each compile command, without evaluating #if, so conditional headers
are read too. The output is the same for the same input. The script only uses
the Python 3 standard library and needs no network.

A notice is a comment that mentions a copyright, licence or permission. It is
left out only when it is OpenCV's own header (the "License Agreement For Open
Source Computer Vision Library" or "This file is part of OpenCV project" text)
and names no copyright holder other than those in OpenCV's COPYRIGHT file.
Comments that credit code with a link and no licence text are listed
separately for review.

Exit status 1 means a required name is compiled in but missing from the
output, or the input is unusable.
"""

import argparse
import json
import os
import re
import shlex
import sys

# Authors of adapted code whose notices must be in the output when their code is compiled.
REQUIRED = {
    "FAST (Rosten)": r"Rosten",
    "SQPnP (Terzakis)": r"Terzakis",
    "P3P (Larsson)": r"Larsson",
    "RHO (Bilaniuk)": r"Bilaniuk",
    "Mersenne Twister (Matsumoto)": r"Matsumoto",
    "tiktoken (OpenAI)": r"OpenAI",
    "ggml": r"\bggml\b",
    "StackBlur (Klingemann)": r"Klingemann",
}

SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".m", ".mm", ".s", ".S", ".asm"}
INCLUDE = re.compile(r'^[ \t]*[#%][ \t]*include[ \t]*([<"])([^>"\n]+)[>"]', re.M)
NOTICE = re.compile(
    r"copyright|\(c\)\s*\d|©|licen[cs]|permission is hereby granted|permission to use"
    r"|redistribution and use|all rights reserved|public domain|spdx-license-identifier",
    re.I)
OPENCV_MARKERS = (
    "license agreement for open source computer vision library",
    "this file is part of opencv project",
    "it is subject to the license terms in the license file",
)
# Text that grants or limits rights. OpenCV's own short header has none of it.
TERMS = re.compile(
    r"redistribution and use|permission is hereby granted|permission to use|licensed under"
    r"|general public license|\bgpl\b|\blgpl\b|mit license|bsd|apache|mozilla|creative commons"
    r"|public domain|as is|warrant|patent|non-?commercial|provided that",
    re.I)
HOLDER_LINE = re.compile(r"(?:copyright\b[^a-z0-9\n]{0,12}|\(c\)\s*|©\s*)(\d{4}\b.*)", re.I)
# Phrases that say code came from elsewhere. A link must be on the same or a nearby line.
CREDIT = re.compile(
    r"based on (?:the )?(?:code|implementation|source|example)|code (?:from|written by)"
    r"|adapted from|ported from|derived from|taken from|borrowed from|modified from|copied from"
    r"|port of|original (?:code|implementation|source)|implementation from|has referenced",
    re.I)
LINK = re.compile(r"https?://\S+|www\.\S+", re.I)


def read_text(path):
    with open(path, "rb") as handle:
        data = handle.read()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def comments(text, suffix):
    """Yield (first line number, raw comment text) for each comment block."""
    if suffix == ".asm":
        yield from line_comments(text, ";")
        return
    blocks = []
    i, line, n = 0, 1, len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "*":
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            blocks.append([line, text[i:end], False])
            line += text.count("\n", i, end)
            i = end
        elif c == "/" and nxt == "/":
            end = text.find("\n", i)
            end = n if end < 0 else end
            # Join // comments on consecutive lines into one block.
            if blocks and blocks[-1][2] and blocks[-1][0] + blocks[-1][1].count("\n") + 1 == line:
                blocks[-1][1] += "\n" + text[i:end]
            else:
                blocks.append([line, text[i:end], True])
            i = end
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            line += text.count("\n", i, min(j + 1, n))
            i = j + 1
        else:
            if c == "\n":
                line += 1
            i += 1
    for start, body, _ in blocks:
        yield start, body


def line_comments(text, marker):
    block, start = [], 0
    for number, raw in enumerate(text.splitlines(), 1):
        position = raw.find(marker)
        if position >= 0 and not raw[:position].strip():
            if not block:
                start = number
            block.append(raw[position:])
        elif block:
            yield start, "\n".join(block)
            block = []
    if block:
        yield start, "\n".join(block)


def clean(raw):
    """Remove comment markers and surrounding blank lines, keep the wording and layout."""
    lines = []
    for line in raw.splitlines():
        line = line.rstrip()
        line = re.sub(r"^\s*(/\*+|\*+/|//+!?<?|;+|\*+(?!/))", "", line, count=1)
        line = re.sub(r"\*+/\s*$", "", line).rstrip()
        # Decoration such as OpenCV's /*M//////  //M*/ frame or a lone backslash.
        if re.fullmatch(r"\s*M?[/*=\-\\]{4,}M?|\s*M|\s*\\+", line):
            line = ""
        lines.append(line)
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    indent = min((len(l) - len(l.lstrip()) for l in lines if l.strip()), default=0)
    text = "\n".join(l[indent:] for l in lines)
    return re.sub(r"\n{3,}", "\n\n", text)


def holder_key(text):
    text = text.lower()
    text = re.sub(r"all rights reserved.*", "", text)
    text = re.sub(r"[\d\-–,.;:()]+", " ", text)
    text = re.sub(r"\b(inc|corporation|corp|ltd|llc|co|the)\b", " ", text)
    return " ".join(text.split())


def opencv_holders(source):
    path = os.path.join(source, "COPYRIGHT")
    holders = set()
    for line in read_text(path).splitlines():
        match = HOLDER_LINE.search(line)
        if match:
            holders.add(holder_key(match.group(1)))
    if not holders:
        raise SystemExit("No copyright holders found in " + path)
    return holders


def is_opencv_header(text, holders):
    lower = " ".join(text.lower().split())
    names = [holder_key(m.group(1)) for m in HOLDER_LINE.finditer(text)]
    if any(name not in holders for name in names):
        return False
    if any(marker in lower for marker in OPENCV_MARKERS):
        return True
    # A bare line such as "Copyright (C) 2018 Intel Corporation" under OpenCV's licence.
    rest = re.sub(r"spdx-license-identifier:\s*apache-2\.0", "", lower)
    return bool(names) and not TERMS.search(rest)


def compile_database(path, source):
    with open(path, encoding="utf-8") as handle:
        entries = json.load(handle)
    result = []
    for entry in entries:
        directory = entry.get("directory", "")
        args = entry.get("arguments") or shlex.split(entry.get("command", ""))
        name = os.path.normpath(os.path.join(directory, entry["file"]))
        if os.path.splitext(name)[1] not in SOURCE_SUFFIXES or not inside(name, source):
            continue
        paths, i = [], 0
        while i < len(args):
            arg = args[i]
            for flag in ("-I", "-isystem", "-iquote", "-idirafter"):
                if arg == flag and i + 1 < len(args):
                    paths.append(args[i + 1])
                    i += 1
                elif arg.startswith(flag) and len(arg) > len(flag) and flag == "-I":
                    paths.append(arg[2:])
            i += 1
        paths = [os.path.normpath(os.path.join(directory, p)) for p in paths]
        result.append((name, tuple(paths)))
    return result


def inside(path, root):
    return os.path.commonpath([os.path.abspath(path), root]) == root


def resolve(name, kind, current, paths, source, cache):
    key = (name, kind, current if kind == '"' else "", paths)
    if key in cache:
        return cache[key]
    candidates = ([os.path.dirname(current)] if kind == '"' else []) + list(paths)
    found = None
    for directory in candidates:
        path = os.path.normpath(os.path.join(directory, name))
        if os.path.isfile(path):
            found = path
            break
    if found is not None and not inside(found, source):
        found = None
    cache[key] = found
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", required=True)
    parser.add_argument("--compile-commands", action="append", default=[])
    parser.add_argument("--sources", action="append", default=[])
    parser.add_argument("--headers", action="append", default=[])
    parser.add_argument("--require", action="append", default=[])
    parser.add_argument("--output", required=True)
    options = parser.parse_args()

    source = os.path.realpath(options.source)
    holders = opencv_holders(source)
    units = []
    for path in options.compile_commands:
        units += compile_database(path, source)
    for path in options.sources:
        for line in read_text(path).splitlines():
            if line.strip():
                name = os.path.normpath(os.path.join(source, line.strip()))
                if inside(name, source):
                    units.append((name, ()))
    if not units:
        raise SystemExit("No compiled OpenCV sources in the input")

    # Each compiled file and, transitively, every header it includes from the source tree.
    files = {}
    cache = {}
    compiled = set()
    for unit, paths in sorted(set(units)):
        compiled.add(unit)
        pending = [unit]
        seen = set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            if current not in files:
                files[current] = read_text(current)
            for kind, name in INCLUDE.findall(files[current]):
                found = resolve(name.strip(), kind, current, paths, source, cache)
                if found is not None and found not in seen:
                    pending.append(found)
    labels = {path: os.path.relpath(path, source) for path in files}
    for directory in options.headers:
        root = os.path.realpath(directory)
        for base, dirs, names in os.walk(root):
            dirs.sort()
            for name in sorted(names):
                path = os.path.join(base, name)
                files[path] = read_text(path)
                labels[path] = "installed include/" + os.path.relpath(path, root)

    notices = {}
    credits = {}
    for path in sorted(files, key=lambda p: labels[p]):
        suffix = os.path.splitext(path)[1]
        for line, raw in comments(files[path], suffix):
            text = clean(raw)
            if NOTICE.search(text):
                if not is_opencv_header(text, holders):
                    notices.setdefault(text, set()).add(labels[path])
            else:
                rows = text.splitlines()
                for i, row in enumerate(rows):
                    near = rows[max(0, i - 1):i + 3]
                    if CREDIT.search(row) and any(LINK.search(r) for r in near):
                        quote = " ".join(" ".join(r.split()) for r in near if r.strip())
                        credits.setdefault(quote, set()).add("%s:%d" % (labels[path], line + i))

    ordered = sorted(notices.items(), key=lambda item: (sorted(item[1])[0], item[0]))
    out = [
        "Licence notices found in the OpenCV source files compiled into this library,",
        "and in its installed headers. OpenCV itself is under the Apache License 2.0",
        "(see LICENSE); its own file header is left out below. Each distinct notice",
        "appears once, followed by the files that contain it.",
        "",
        "Files scanned: %d (%d compiled, %d included or installed headers)"
        % (len(files), len(compiled), len(files) - len(compiled)),
        "Distinct notices: %d" % len(ordered),
        "",
    ]
    for number, (text, where) in enumerate(ordered, 1):
        out.append("=" * 78)
        out.append("Notice %d of %d, in:" % (number, len(ordered)))
        out += ["  " + label for label in sorted(where)]
        out.append("-" * 78)
        out.append(text)
        out.append("")
    out.append("=" * 78)
    out.append("Code credited with a link but no licence text, for review (%d):" % len(credits))
    out.append("-" * 78)
    for quote, where in sorted(credits.items(), key=lambda item: (sorted(item[1])[0], item[0])):
        out.append("%s\n    %s" % (", ".join(sorted(where)), quote))
    output = "\n".join(out) + "\n"

    missing = []
    required = dict(REQUIRED)
    required.update({name: re.escape(name) for name in options.require})
    notice_text = "\n".join(notices)
    for label, pattern in sorted(required.items()):
        expression = re.compile(pattern, re.I)
        present = sorted(labels[p] for p in files if expression.search(files[p]))
        if present and not expression.search(notice_text):
            missing.append("%s (in %s)" % (label, ", ".join(present[:3])))
        elif not present:
            print("Not compiled in: " + label)

    with open(options.output, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(output)
    print("Scanned %d files (%d compiled), wrote %d distinct notices and %d link credits to %s"
          % (len(files), len(compiled), len(ordered), len(credits), os.path.basename(options.output)))
    if missing:
        print("Missing from the notices: " + "; ".join(missing), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
