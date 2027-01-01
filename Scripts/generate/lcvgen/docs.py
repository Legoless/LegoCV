"""Turns OpenCV's Doxygen comments into Swift documentation comments."""

import functools
import re
import textwrap

_TAG = r"(?:^|(?<=\s))[@\\]"


def _lines(doc):
    """The comment without its leading asterisks."""
    lines = []
    for line in doc.expandtabs(4).splitlines():
        if re.match(r"^\s*\*?\s*Authors?:", line, re.I):
            continue
        lines.append(re.sub(r"^\s*\*(?!\*)\s?", "", line).rstrip())
    return lines


@functools.lru_cache(maxsize=None)
def _sections(doc):
    """Splits a comment into its text, {parameter: text} and the description of the result."""
    main, parameters, returns = [], {}, []
    target = main
    for line in _lines(doc):
        found = re.match(r"^\s*[@\\]param(?:\[[\w,]*\])?\s+([\w,.]+)\s*(.*)$", line)
        if found:
            target = []
            for name in found.group(1).split(","):
                parameters[name.strip()] = target
            target.append(found.group(2))
            continue
        found = re.match(r"^\s*[@\\]returns?\b:?\s*(.*)$", line)
        if found:
            target = returns
            target.append(found.group(1))
            continue
        if target is not main and (re.match(r"^\s*[@\\](note|sa|see|brief|code|deprecated|warning)\b", line)
                                   or (not line.strip() and target is returns)):
            target = main
        elif target is not main and not line.strip():
            # A parameter ends at an empty line, unless the next text is indented.
            target = main
        target.append(line)
    return "\n".join(main), {k: "\n".join(v) for k, v in parameters.items()}, "\n".join(returns)


def parameter_docs(doc):
    return _sections(doc or "")[1]


def is_deprecated(doc):
    return bool(re.search(r"[@\\]deprecated\b", doc or ""))


def _inline(text):
    """Markup inside a line."""
    text = re.sub(r"[@\\]f\$(.*?)[@\\]f\$", lambda m: "`" + " ".join(m.group(1).replace("`", "'").split()) + "`", text, flags=re.S)
    text = re.sub(r"[@\\]ref\s+[\w:.()-]+\s+\"([^\"]+)\"", r"\1", text)
    text = re.sub(r"[@\\](?:ref|p|c|a|b|e|em|link)\s+([\w:.]*\w(?:\(\))?)", r"`\1`", text)
    text = re.sub(r"\s*[@\\]cite\s+(\w+)", r" (\1)", text)
    text = re.sub(r"[@\\]endlink\b", "", text)
    text = re.sub(r"(?<![\w`&/#.])#([A-Za-z_]\w*(?:::\w+)*)", r"`\1`", text)
    text = re.sub(r"</?(?:b|i|em|strong|code|tt|br|p|ul|ol|sub|sup|a)(?:\s[^>]*)?/?>", "", text)
    return re.sub(r"<li>", "- ", re.sub(r"</li>", "", text))


_BLOCK_START = re.compile(r"^\s*[@\\](code\b|verbatim\b|f\[|f\{\w+\*?\}\{?|dot\b|startuml\b|internal\b|cond\b)(?:\{(\.?\w+)\})?(.*)$")
_BLOCK_END = re.compile(r"^(.*?)[@\\](endcode|endverbatim|f\]|f\}|enddot|enduml|endinternal|endcond)")
_DROPPED = re.compile(r"^\s*(?:[@\\](?:snippet|include|includelineno|dontinclude|skip|until|line|anchor|ingroup|addtogroup|defgroup"
                      r"|image|tableofcontents|subpage|example|file|author|date|since|copydoc|overload|hideinitializer)\b"
                      r"|!\[|[@\\][{}]|\|?\s*:?-{3,}.*\|)")


def _body(text):
    """Markdown lines for a piece of Doxygen text."""
    result, block, language = [], None, ""
    for line in text.splitlines():
        if block is not None:
            end = _BLOCK_END.match(line)
            content = end.group(1) if end else line
            if content.strip() or not end:
                block.append(content)
            if end:
                if language is not None:
                    lines = textwrap.dedent("\n".join(block)).strip("\n").splitlines()
                    result += ["", "```" + language] + lines + ["```", ""]
                block = None
            continue
        start = _BLOCK_START.match(line)
        if start:
            kind = start.group(1)
            language = None if kind in ("dot", "startuml", "internal", "cond") else \
                "tex" if kind.startswith("f") else \
                {"cpp": "cpp", "py": "python", "python": "python"}.get((start.group(2) or "cpp").lstrip("."), "") \
                if kind == "code" else ""
            rest = start.group(3) or ""
            end = _BLOCK_END.match(rest)
            if end:
                result += ["", "```" + language, end.group(1).strip(), "```", ""] if language is not None else []
            else:
                block = [rest] if rest.strip() else []
            continue
        formula = re.match(r"^(.*?)[@\\]f\[(.*?)(?:[@\\]f\](.*))?$", line)
        if formula and formula.group(2) is not None and "\\f[" in line:
            if formula.group(1).strip():
                result.append(formula.group(1).strip())
            if formula.group(3) is None:
                block, language = [formula.group(2)], "tex"
            else:
                result += ["", "```tex", formula.group(2).strip(), "```", "", formula.group(3).strip()]
            continue
        if _DROPPED.match(line):
            continue
        line = re.sub(r"^(\s*)[@\\](?:brief|details|short)\s*", r"\1", line)
        note = re.match(r"^\s*[@\\](note|warning|attention|remarks?|deprecated|todo)\b:?\s*(.*)$", line)
        if note:
            name = {"note": "Note", "remark": "Note", "remarks": "Note", "attention": "Important",
                    "warning": "Warning", "deprecated": "Deprecated", "todo": "Note"}[note.group(1)]
            result += ["", f"{name}: {note.group(2)}".rstrip()]
            continue
        see = re.match(r"^\s*[@\\](?:sa|see)\b:?\s*(.*)$", line)
        if see:
            result += ["", "See also: " + see.group(1)]
            continue
        line = re.sub(r"^\s*[@\\](?:section|subsection|subsubsection|paragraph|par)\s+(?:\w+\s+)?(.*)$", r"**\1**", line)
        result.append(line)
    if block is not None and language is not None:
        result += ["```" + language] + textwrap.dedent("\n".join(block)).splitlines() + ["```"]
    return _tidy(result)


def _tidy(lines):
    """Inline markup outside code blocks, no double empty lines, and no stray indentation."""
    result, code, paragraph = [], False, []

    def flush():
        if paragraph:
            result.extend(_inline("\n".join(paragraph)).splitlines())
            paragraph.clear()

    for line in lines:
        if line.strip().startswith("```"):
            flush()
            code = not code
            result.append(line.strip())
        elif code:
            result.append(line.rstrip())
        else:
            # Four spaces would make a code block. Keep nesting in lists only.
            indent = len(line) - len(line.lstrip())
            is_item = re.match(r"\s*(?:[-*+]|\d+\.)\s", line)
            paragraph.append((" " * (min(indent, 2) if is_item or indent < 4 else 2) + line.strip()).rstrip())
    flush()
    clean = []
    for line in result:
        if not line and (not clean or not clean[-1]):
            continue
        clean.append(line)
    while clean and not clean[-1]:
        clean.pop()
    return clean


def _flat(text):
    """One paragraph, for a list item. Formulas and code stay on the line."""
    text = re.sub(r"[@\\]f\[(.*?)[@\\]f\]", lambda m: "`" + " ".join(m.group(1).split()) + "`", text, flags=re.S)
    text = re.sub(r"[@\\]f\{\w+\*?\}\{?(.*?)[@\\]f\}", lambda m: "`" + " ".join(m.group(1).split()) + "`", text, flags=re.S)
    kept = [line for line in text.splitlines() if not _DROPPED.match(line)]
    text = re.sub(r"[@\\](?:code|endcode|verbatim|endverbatim|note|brief|sa|see)\b(?:\{\.?\w+\})?", "", " ".join(kept))
    return " ".join(_inline(text).split())


def text(doc):
    """The description of a class, field or constant."""
    main, _, _ = _sections(doc or "")
    return _body(main)


def brief(doc):
    lines = []
    for line in text(doc):
        if not line.strip():
            break
        lines.append(line)
    return lines


def function(doc, inputs, outputs, result_label, source_name, notes=(), corrections=None):
    """The comment of a method. `inputs` and `outputs` are (argument name in C++, name in Swift)."""
    main, parameters, returns = _sections(doc or "")
    if corrections:
        parameters = {**parameters, **corrections}
    lines = _body(main)
    lines += ([""] if lines else []) + [*notes, f"C++: `{source_name}`"]
    described = [(swift, _flat(parameters[name])) for name, swift in inputs if name in parameters]
    described = [(n, t) for n, t in described if t]
    if described:
        lines += ["", "- Parameters:"] + [f"  - {name}: {words}" for name, words in described]
    results = []
    if result_label is not None and returns.strip():
        results.append((result_label, _flat(returns)))
    results += [(swift, _flat(parameters[name])) for name, swift in outputs if _flat(parameters.get(name, ""))]
    if len(results) == 1 and len(outputs) + (result_label is not None) == 1:
        lines.append(f"- Returns: {results[0][1]}")
    elif results:
        lines.append("- Returns: " + " ".join(f"`{name}`: {_sentence(words)}" for name, words in results))
    return lines


def _sentence(words):
    return words if words.endswith((".", "!", "?", ":")) else words + "."


def comment(lines, indent):
    pad = " " * indent
    return "".join(f"{pad}/// {line}".rstrip() + "\n" for line in lines)
