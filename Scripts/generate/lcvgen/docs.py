"""Turns OpenCV's Doxygen comments into Swift documentation comments."""

import functools
import re
import textwrap

_TAG = r"(?:^|(?<=\s))[@\\]"


# Expand OpenCV's macros from doc/mymath.js into standard TeX for Swift documentation.
_MACROS = {
    "fork": (4, r"\begin{cases} #1 & \text{#2}\\ #3 & \text{#4} \end{cases}"),
    "forkthree": (6, r"\begin{cases} #1 & \text{#2}\\ #3 & \text{#4}\\ #5 & \text{#6} \end{cases}"),
    "vecthree": (3, r"\begin{bmatrix} #1\\ #2\\ #3 \end{bmatrix}"),
    "vecthreethree": (9, r"\begin{bmatrix} #1 & #2 & #3\\ #4 & #5 & #6\\ #7 & #8 & #9 \end{bmatrix}"),
    "cameramatrix": (1, r"#1 = \begin{bmatrix} f_x & 0 & c_x\\ 0 & f_y & c_y\\ 0 & 0 & 1 \end{bmatrix}"),
    "distcoeffs": (0, r"(k_1, k_2, p_1, p_2[, k_3[, k_4, k_5, k_6[, s_1, s_2, s_3, s_4[, \tau_x, \tau_y]]]])"
                      r"\text{ of 4, 5, 8, 12 or 14 elements}"),
    "distcoeffsfisheye": (0, "(k_1, k_2, k_3, k_4)"),
    "hdotsfor": (1, r"\dots"),
}
_MACRO = re.compile(r"\\(" + "|".join(_MACROS) + r")(?![A-Za-z])")


def _expand(doc):
    """Writes out OpenCV's own TeX macros."""
    found = _MACRO.search(doc)
    while found:
        count, result = _MACROS[found.group(1)]
        position, arguments = found.end(), []
        for _ in range(count):
            start = position = doc.index("{", position) + 1
            depth = 1
            while depth:
                depth += (doc[position] == "{") - (doc[position] == "}")
                position += 1
            arguments.append(" ".join(doc[start:position - 1].split()))
        result = re.sub(r"#(\d)", lambda m: arguments[int(m.group(1)) - 1], result)
        doc = doc[:found.start()] + result + doc[position:]
        found = _MACRO.search(doc, found.start())
    return doc


def _lines(doc):
    """The comment without its leading asterisks."""
    lines = []
    for line in _expand(doc).expandtabs(4).splitlines():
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
        found = re.match(r"^\s*[@\\]param\b\s*(?:\[[\w, ]*\])?\s*([\w,.]+)\s*(.*)$", line)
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
        if not line.strip() or re.match(r"^\s*[@\\](note|sa|see|brief|details|code|deprecated|warning)\b", line):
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
    text = re.sub(r"[@\\](?:endlink|details|brief|short)\b", "", text)
    text = re.sub(r"[@\\](?:sa|see)\b:?", "See also:", text)
    text = re.sub(r"[@\\]note\b:?", "Note:", text)
    text = re.sub(r"[@\\]throws?\b", "Throws", text)
    text = re.sub(r"(?<!\w)%(?=[A-Z])", "", text)        # keeps Doxygen from making a link
    text = re.sub(r"(?<![\w`&/#.])#([A-Za-z_]\w*(?:::\w+)*)", r"`\1`", text)
    text = re.sub(r"</?(?:b|i|em|strong|code|tt|br|p|ul|ol|sub|sup|a|dfn)(?:\s[^>]*)?/?>", "", text, flags=re.I)
    return re.sub(r"<li>", "- ", re.sub(r"</li>", "", text))


_BLOCK_START = re.compile(r"^\s*[@\\](code\b|verbatim\b|f\[|f\{\w+\*?\}\{?|dot\b|startuml\b|internal\b|cond\b)(?:\{(\.?\w+)\})?(.*)$")
_BLOCK_END = re.compile(r"^(.*?)[@\\](endcode|endverbatim|f\]|f\}|enddot|enduml|endinternal|endcond)")
_DROPPED = re.compile(r"^\s*(?:[@\\](?:snippet|include|includelineno|dontinclude|skip|until|line|anchor|ingroup|addtogroup|defgroup"
                      r"|image|tableofcontents|subpage|example|file|author|date|since|copydoc|name|overload|hideinitializer)\b"
                      r"|\\?\*{5,}\s*$"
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
    for line, following in zip(result, result[1:] + [""]):
        line = re.sub(r"\s*\\n$", r" \\" if following else "", line)      # a line break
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
    return " ".join(re.sub(r"\\n(?=\s|$)", "", _inline(text)).split())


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


def destination(doc, name, swift, zeroed, corrections=None):
    """Describe the local Swift parameter of an into: overload, including outputs with no C++ comment."""
    _, parameters, returns = _sections(doc or "")
    if corrections:
        parameters = {**parameters, **corrections}
    words = _flat(returns if name == "result" else parameters.get(name, ""))
    description = _sentence(words) if words else "The destination matrix."
    storage = ("Its contents are replaced. Unwritten elements are zero." if zeroed else
               "OpenCV can reuse its pixels when they are exclusive and the shape and type fit.")
    return f"- Parameter {swift}: {description} {storage}"


def comment(lines, indent):
    pad = " " * indent
    return "".join(f"{pad}/// {line}".rstrip() + "\n" for line in lines)
