"""Turns the C++ default of an argument into a Swift expression."""

import re

_CONSTANTS = {
    "CV_PI": ("Double.pi", float), "M_PI": ("Double.pi", float),
    "DBL_MAX": ("Double.greatestFiniteMagnitude", float), "-DBL_MAX": ("-Double.greatestFiniteMagnitude", float),
    "FLT_MAX": ("Float.greatestFiniteMagnitude", float), "-FLT_MAX": ("-Float.greatestFiniteMagnitude", float),
    "INT_MAX": ("Int(Int32.max)", int), "INT_MIN": ("Int(Int32.min)", int),
}
DEPTHS = {
    "CV_8U": "uint8", "CV_8S": "int8", "CV_16U": "uint16", "CV_16S": "int16", "CV_32S": "int32",
    "CV_32F": "float32", "CV_64F": "float64",
}
_NUMBER = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?[fFuUlL]*$")


def split_arguments(text):
    """Splits at the commas that are not inside brackets."""
    parts, depth, current = [], 0, ""
    for character in text:
        if character in "(<{[":
            depth += 1
        elif character in ")>}]":
            depth -= 1
        if character == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += character
    if current.strip():
        parts.append(current.strip())
    return parts


def _number(text, type_):
    text = text.strip()
    if type_.swift == "Bool":
        return {"true": "true", "false": "false", "0": "false", "1": "true"}.get(text)
    if text in _CONSTANTS:
        value, kind = _CONSTANTS[text]
        if kind is float and type_.swift not in ("Float", "Double"):
            return None
        if text.lstrip("-").startswith(("DBL", "FLT")) and not value.lstrip("-").startswith(type_.swift):
            return None
        return value
    if _NUMBER.match(text):
        text = text.rstrip("fFuUlL")
        if type_.swift in ("Float", "Double"):
            if "." not in text:
                return text
            whole, _, fraction = text.partition(".")
            sign = whole[:1] if whole[:1] in "+-" else ""
            whole = whole.lstrip("+-") or "0"
            if fraction == "" or fraction[:1] in "eE":
                fraction = "0" + fraction
            return f"{sign}{whole}.{fraction}"
        return text if re.match(r"[-+]?\d+$", text) else None
    product = re.match(r"^(\w+)\s*([*/])\s*([\d.]+)$", text)
    if product and type_.swift == "Double":
        left, right = _number(product.group(1), type_), _number(product.group(3), type_)
        if left and right:
            return f"{left} {product.group(2)} {right}"
    return None


def _enum(text, info):
    values = {}
    for part in re.split(r"[|+]", text):
        part = part.strip().strip("()").strip()
        if part == "0" and info.options:
            continue
        if re.match(r"-?\d+$", part):
            case = next((c for c, value, _ in info.cases if value == int(part)), None)
            if case is None:
                return None
        else:
            case = info.by_constant.get(part.rsplit("::", 1)[-1])
            if case is None:
                return None
        values[case] = True
    if info.options and len(values) != 1:
        return "[" + ", ".join("." + v for v in values) + "]"
    return "." + next(iter(values)) if len(values) == 1 else None


def _value(text, info):
    simple = info.cpp.rsplit("::", 1)[-1]
    text = re.sub(r"^(cv::|Cv)", "", text)
    if text in (f"{simple}::all()", "Range::all()") and simple == "Range":
        return f"{info.swift}.all"
    match = re.match(r"^(?:[\w:]*::)?(\w+)(::all)?\s*\((.*)\)$", text, re.S)
    if not match or match.group(1) != simple:
        return None
    arguments = split_arguments(match.group(3))
    if match.group(2):
        value = _number(arguments[0], info.fields[0].type) if len(arguments) == 1 else None
        return f"{info.swift}.all({value})" if value else None
    if not arguments:
        return f"{info.swift}()"
    if info.style == "vector":
        values = [translate(a, info.fields[0].type) for a in arguments]
        return f"{info.swift}({', '.join(values)})" if all(values) else None
    if info.style == "memberwise" and len(arguments) == len(info.fields):
        values = [translate(a, f.type) for a, f in zip(arguments, info.fields)]
        if all(values):
            return f"{info.swift}({', '.join(f'{f.name}: {v}' for f, v in zip(info.fields, values))})"
    return None


def translate(text, type_):
    """The Swift default, or None when only C++ can say what it is."""
    text = text.strip()
    if type_.kind == "number":
        return _number(text, type_)
    if type_.kind == "text":
        if text in ("String()", "cv::String()", "std::string()", "string()", '""'):
            return '""'
        return text if re.match(r'^"[^"\\]*"$', text) else None
    if type_.kind == "list":
        return "[]" if re.match(r"^(std::|cv::)?vector\s*<.*>\s*\(\)$", text) or text in ("{}",) else None
    if type_.kind == "enum":
        return _enum(text, type_.of)
    if type_.kind == "depth":
        if text == "-1" and type_.swift.endswith("?"):
            return "nil"
        return "." + DEPTHS[text] if text in DEPTHS else None
    if type_.kind == "value":
        if re.fullmatch(r"\{\s*\}", text) and not type_.of.source:
            return f"{type_.swift}()"
        return _value(text, type_.of)
    return None
