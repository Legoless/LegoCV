"""How OpenCV names become Swift names. README.md describes the rules."""

import re

# Top-level names of Swift, Foundation and SwiftUI that OpenCV uses too. These types go into `CV`.
TAKEN = {
    "Animation", "Array", "Character", "Data", "Dictionary", "Error", "Formatter", "Image",
    "Index", "Layer", "Layout", "Path", "Process", "Progress", "Range", "Result", "Scanner",
    "Scene", "Set", "Shape", "State", "Stream", "String", "Text", "Timer", "Transform", "Unit",
    "View",
}

_KEYWORDS = set("""
associatedtype class deinit enum extension fileprivate func import init inout internal let open
operator private precedencegroup protocol public rethrows static struct subscript typealias var
break case catch continue default defer do else fallthrough for guard if in repeat return throw
switch where while Any as false is nil self Self super throws true try
""".split())


def escaped(name):
    """A declaration or a use of a name, in backticks when it is a keyword."""
    return f"`{name}`" if name in _KEYWORDS else name


def label(name):
    """An argument label. Swift accepts every keyword there except these three."""
    return f"`{name}`" if name in ("inout", "let", "var") else name


def argument(name):
    """OpenCV's argument name without the underscores some headers put in front of it."""
    stripped = name.lstrip("_")
    return stripped if stripped and not stripped[0].isdigit() else name


def parameter(name):
    """The Swift name of an argument or field: try_use_gpu -> tryUseGpu, Func -> func. Symbols such as
    K, R or P1 stay, because the formulas in OpenCV's documentation tell R from r."""
    words = [w for w in name.split("_") if w]
    if words[0][0].isdigit():
        return name                 # _3dImage
    if len(words) == 1 and re.fullmatch(r"[A-Z]\d*", words[0]):
        return words[0]
    result = words[0][:1].lower() + words[0][1:]
    for word in words[1:]:
        result += ("_" if result[-1].isdigit() and word[0].isdigit() else "") + word[0].upper() + word[1:]
    return result


def _words(name):
    """COLOR_BayerBG2BGR -> ["COLOR", "Bayer", "BG2BGR"]; StsNoMem -> ["Sts", "No", "Mem"]."""
    words = []
    for part in name.split("_"):
        words += [w for w in re.split(r"(?<=[a-z])(?=[A-Z])", part) if w]
    return words


def _join(words):
    """["XYZ", "D65", "10"] -> xyzD65_10. Two numbers keep the underscore between them."""
    result = words[0].lower()
    for word in words[1:]:
        gap = "_" if result[-1:].isdigit() and word[:1].isdigit() else ""
        result += gap + word[:1].upper() + word[1:].lower()
    return result


def lower_camel(name):
    return _join(_words(name))


def constant_names(names, prefixes):
    """Strip only the reviewed prefixes. Adding another constant must not change existing names."""
    result = {}
    for name in names:
        prefix = next((p for p in prefixes if name.startswith(p)), "")
        rest = name[len(prefix):]
        if rest[:1].isdigit():     # LINE_4 -> line4
            rest = prefix.rstrip("_").split("_")[-1] + "_" + rest
        result[name] = lower_camel(rest)
    return result
