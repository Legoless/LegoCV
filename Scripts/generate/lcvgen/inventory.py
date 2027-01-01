"""Counts OpenCV's wrapper marks in the headers without hdr_parser, to notice what the parser drops.

It ignores preprocessor conditions on purpose, so a declaration that a macro hides is noticed too.
It reads every header of a module, including those that source.py leaves out.
"""

import re
from collections import Counter

from .defaults import split_arguments

_MARK = re.compile(r"\bCV_(EXPORTS_W(?:_SIMPLE|_MAP|_PARAMS)?|EXPORTS_AS|WRAP(?:_AS|_PHANTOM|_MAPPABLE)?|PROP(?:_RW)?)\b")
_SKIPPED_TEXT = re.compile(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\\n])*"|^[ \t]*#(?:[^\n]*\\\n)*[^\n]*', re.S | re.M)
_PAIRS = {"(": ")", "<": ">", "{": "}"}


def _blank(match):
    return re.sub(r"[^\n]", " ", match.group())


def _balanced(text, start, opening="("):
    """The position after the bracket that closes the one at `start`."""
    depth = 0
    for position in range(start, len(text)):
        depth += (text[position] == opening) - (text[position] == _PAIRS[opening])
        if depth == 0:
            return position + 1
    raise SystemExit("error: unbalanced brackets in a header")


def _statement(text, start):
    """The declaration after a mark: up to the `;` or the body, whichever comes first."""
    depth = 0
    for position in range(start, len(text)):
        character = text[position]
        depth += (character == "(") - (character == ")")
        if depth < 0 or depth == 0 and character in ";{":
            return text[start:position]
    return text[start:]


def _callee(statement):
    """The function's name, or None for a field."""
    depth = 0
    for position, character in enumerate(statement):
        if character == "=" and depth == 0 and "operator" not in statement[:position]:
            return None
        depth += (character == "<") - (character == ">")
        if character == "(" and depth == 0:
            head = statement[:position].rstrip()
            if re.search(r"\boperator$", head):
                return "operator ()"
            found = re.search(r"(?:\boperator\s*[^\w\s]+|\w+)$", head)
            return found.group() if found else None
    return None


def marks(text):
    """Counter of (kind, simple name) for the marked declarations in a header's text."""
    text = _SKIPPED_TEXT.sub(_blank, text)
    found, done = Counter(), 0
    for match in _MARK.finditer(text):
        mark, start = match.group(1), match.end()
        if match.start() < done:
            continue         # a second mark on the same declaration
        if mark == "WRAP_MAPPABLE":
            continue         # a conversion for Python only, without a declaration
        if mark == "WRAP_PHANTOM":
            done = _balanced(text, text.index("(", start))
            found["function", _callee(text[text.index("(", start) + 1:done - 1])] += 1
            continue
        if mark in ("EXPORTS_AS", "WRAP_AS"):
            start = _balanced(text, text.index("(", start))
        statement = _statement(text, start)
        done = start + len(statement)
        if re.search(r"\b(class|struct)\s+$", text[max(0, match.start() - 40):match.start()]):
            if text[done] == "{":    # not a forward declaration
                found["class", re.match(r"\s*(?:\w+\([^)]*\)\s*)*(\w+)", statement).group(1)] += 1
            continue
        name = _callee(statement)
        if name:
            if "~" + name not in statement:
                found["function", name] += 1
        elif mark.startswith("PROP"):
            for part in split_arguments(statement):
                found["field", re.findall(r"\w+", part.partition("=")[0])[-1]] += 1
        else:
            raise SystemExit(f"error: no name in the marked declaration {' '.join(statement.split())!r}")
    return found


def check(source, modules, functions, classes):
    """Stops when hdr_parser returned fewer or more declarations than the headers mark."""
    parsed = {}
    extra = {c.name for c in classes if not c.wrapped}
    for function in functions:
        if function.owner in extra:
            continue
        parsed.setdefault(function.header, Counter())["function", function.simple_name] += 1
    for c in classes:
        if not c.wrapped:
            continue
        here = parsed.setdefault(c.header, Counter())
        here["class", c.name.rsplit(".", 1)[-1]] += 1
        here.update(("field", p.name) for p in c.properties)
    problems = []
    for module in modules:
        include = source / "modules" / module / "include"
        for path in sorted(p for p in include.rglob("*.h*") if p.is_file()):
            header = path.relative_to(include).as_posix()
            marked, read = marks(path.read_text(encoding="utf-8")), parsed.get(header, Counter())
            problems += [f"{header}: {marked[key]} marked as the {key[0]} {key[1]}, {read[key]} parsed"
                         for key in sorted(marked | read) if marked[key] != read[key]]
    if problems:
        raise SystemExit("error: OpenCV's header parser and the marks in the headers disagree. Teach headers.py to "
                         "read these, or add what hides them to its definitions:\n  " + "\n  ".join(problems))
