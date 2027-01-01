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

Includes and literal header names in macro definitions are resolved with the
-I/-isystem/-iquote paths of each compile command, without evaluating #if.
Only files in the source tree and installed headers are read. Headers generated
in the build tree are not followed. The output is the same for the same input.
The script only uses the Python 3 standard library and needs no network.

A notice is a comment that mentions a copyright, licence, permission or
modification of other code. Only exact copies of OpenCV's short headers are
left out. Older licence agreements are kept in full. Links to code without
licence text are listed separately for review.

Exit status 1 means a required name or comment is missing from the output,
or the input is unusable.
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
    "ZXing": r"\bZXing\b",
    "Microsoft": r"\bMicrosoft\b",
}
JPEG_SIMD_NOTICES = {"jsimdext.inc", "jdct.inc", "jcolsamp.inc"}

SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".m", ".mm", ".s", ".S", ".asm"}
INCLUDE = re.compile(r'^[ \t]*([#%])[ \t]*(?:include|define[ \t]+\w+)[ \t]*([<"])([^>"\n]+)[>"]', re.M)
NOTICE = re.compile(
    r"copyright|\(c\)\s*\d|©|licen|permission|redistribution and use|all rights reserved|public domain",
    re.I)
OPENCV_HEADER = (
    "This file is part of OpenCV project. "
    "It is subject to the license terms in the LICENSE file found in the top-level directory "
    "of this distribution and at http://opencv.org/license.html"
)
# Phrases that say code came from elsewhere. A link must be on the same or a nearby line.
CREDIT = re.compile(
    r"based on (?:the )?(?:code|implementation|source|example)|code (?:from|written by)"
    r"|adapted from|ported from|derived from|taken from|borrowed from|modified from|copied from"
    r"|port of|original (?:code|implementation|source)|implementation from|has referenced",
    re.I)
LINK = re.compile(r"https?://\S+|www\.\S+", re.I)
CODE_LINK = re.compile(
    r"\b(?:stackoverflow\.com|stackexchange\.com|github\.com|githubusercontent\.com"
    r"|gitlab\.com|bitbucket\.org|sourceforge\.net|code\.google\.com|godbolt\.org)/", re.I)

# Check the raw sources independently of comments() and NOTICE. Skip quoted
# literals, then check whole comments, including consecutive line comments.
CHECK_WORDS = re.compile(r"copyright|licen|permission|modified\s+from", re.I)
CHECK_C = re.compile(
    r'''"(?:\\.|[^"\\\n])*"|(?<!\d)'(?:\\.|[^'\\\n])*'|'''
    r"(/\*.*?\*/|//[^\n]*(?:\n[ \t]*//[^\n]*)*)", re.S)
CHECK_NASM = re.compile(r"(;.*(?:\n[ \t]*;.*)*)")


def read_text(path):
    with open(path, "rb") as handle:
        data = handle.read()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def comments(text, nasm):
    """Yield (first line number, raw comment text) for each comment block."""
    if nasm:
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
            # Join consecutive // lines unless there is code between the comments.
            if (blocks and blocks[-1][2] and blocks[-1][0] + blocks[-1][1].count("\n") + 1 == line
                    and not text[text.rfind("\n", 0, i) + 1:i].strip()):
                blocks[-1][1] += "\n" + text[i:end]
            else:
                blocks.append([line, text[i:end], True])
            i = end
        elif c == "'" and i and text[i - 1].isdigit() and nxt.isdigit():
            i += 1  # C++ digit separator, e.g. 1'000 followed by an inline comment.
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
        if block and (position < 0 or raw[:position].strip()):
            yield start, "\n".join(block)
            block = []
        if position >= 0:
            if not block:
                start = number
            block.append(raw[position:])
    if block:
        yield start, "\n".join(block)


def clean(raw):
    """Remove comment markers and surrounding blank lines, keep the wording and layout."""
    lines = []
    for line in raw.splitlines():
        line = line.rstrip()
        if line.strip() == "//M*/":
            line = ""
        line = re.sub(r"^\s*(/\*+|\*+/|//+!?<?|;+|\*+(?!/))", "", line, count=1)
        line = re.sub(r"\*+/\s*$", "", line).rstrip()
        # Decoration such as OpenCV's /*M//////  //M*/ frame or a lone backslash.
        if re.fullmatch(r"\s*M?[/*=\-\\]{4,}M?|\s*\\+", line):
            line = ""
        lines.append(line)
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    indent = min((len(l) - len(l.lstrip()) for l in lines if l.strip()), default=0)
    text = "\n".join(l[indent:] for l in lines)
    return re.sub(r"\n{3,}", "\n\n", text)


def header_key(text):
    """Keep every word, including names. A year or range still occupies one place."""
    return re.sub(r"\b(?:19|20)\d\d(?:[-–](?:19|20)\d\d)?\b", "<year>", " ".join(text.split()))


def opencv_headers(source):
    """Allow only complete headers, with at most one exact line from COPYRIGHT."""
    path = os.path.join(source, "COPYRIGHT")
    lines = {header_key(line) for line in read_text(path).splitlines() if line.startswith("Copyright ")}
    if not lines:
        raise SystemExit("No copyright holders found in " + path)
    return {OPENCV_HEADER, OPENCV_HEADER + "."} | {
        OPENCV_HEADER + ". " + line + " Third party copyrights are property of their respective owners."
        for line in lines
    }


def check_notices(contents, nasm, label, headers, notices):
    for match in (CHECK_NASM if nasm else CHECK_C).finditer(contents):
        raw = match.group(1)
        if raw and CHECK_WORDS.search(raw):
            text = clean(raw)
            if label not in notices.get(text, ()) and header_key(text) not in headers:
                line = contents.count("\n", 0, match.start()) + 1
                raise SystemExit("Missing notice in %s:%d" % (label, line))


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
    headers = opencv_headers(source)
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
    nasm = set()
    required_nasm = set()
    for unit, paths in sorted(set(units)):
        compiled.add(unit)
        if unit.endswith(".asm"):
            nasm.add(unit)
        pending = [unit]
        seen = set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            if current not in files:
                files[current] = read_text(current)
            for directive, kind, name in INCLUDE.findall(files[current]):
                found = resolve(name.strip(), kind, current, paths, source, cache)
                if directive == "%" and os.path.basename(name) in JPEG_SIMD_NOTICES:
                    if found is None:
                        raise SystemExit("Missing libjpeg-turbo SIMD include: " + name)
                    required_nasm.add(found)
                if found is None:
                    continue
                # Both NASM and C++ use .inc files. Follow the include syntax.
                if directive == "%" or current in nasm:
                    nasm.add(found)
                if found not in seen:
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
    omitted = []
    for path in sorted(files, key=lambda p: labels[p]):
        for line, raw in comments(files[path], path in nasm):
            text = clean(raw)
            notice = NOTICE.search(text)
            if notice or re.search(r"modified\s+from", text, re.I):
                if header_key(text) in headers:
                    omitted.append(text)
                else:
                    notices.setdefault(text, set()).add(labels[path])
            if notice:
                continue
            # Use raw lines for positions, even after blank lines in block comments.
            rows = raw.splitlines()
            for i, row in enumerate(rows):
                near = rows[max(0, i - 2):i + 2]
                if CODE_LINK.search(row) or (LINK.search(row) and any(CREDIT.search(r) for r in near)):
                    quote = " ".join(clean("\n".join(near)).split())
                    credits.setdefault(quote, set()).add("%s:%d" % (labels[path], line + i))
        check_notices(files[path], path in nasm, labels[path], headers, notices)

    ordered = sorted(notices.items(), key=lambda item: (sorted(item[1])[0], item[0]))
    excluded = "OpenCV headers left out: %d blocks (%d distinct texts, %d after normalisation)" % (
        len(omitted), len(set(omitted)), len(set(map(header_key, omitted))))
    out = [
        "Licence notices found in the OpenCV source files compiled into this library,",
        "and in its installed headers. OpenCV itself is under the Apache License 2.0",
        "(see LICENSE). Only exact short OpenCV headers are omitted. Each distinct notice",
        "appears once, followed by the files that contain it.",
        "Links for review can also point to documentation and issue reports.",
        "",
        "Files scanned: %d (%d compiled, %d included or installed headers)"
        % (len(files), len(compiled), len(files) - len(compiled)),
        excluded,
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
    for path in sorted(required_nasm):
        if not any(labels[path] in where and os.path.basename(path) in text for text, where in notices.items()):
            missing.append("libjpeg-turbo SIMD: " + labels[path])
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
    print(excluded)
    print("Scanned %d files (%d compiled), wrote %d distinct notices and %d link credits to %s"
          % (len(files), len(compiled), len(ordered), len(credits), os.path.basename(options.output)))
    if missing:
        print("Missing from the notices: " + "; ".join(missing), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
