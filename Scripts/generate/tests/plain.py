"""A second, much simpler reader of OpenCV's headers and of the generated code.

It shares nothing with hdr_parser or lcvgen, so a mistake there shows up as a difference here. It only
knows enough C++ for declarations: scopes, enum constants, parameter names, types and defaults.
"""

from collections import namedtuple
import re

Parameter = namedtuple("Parameter", "type name default")
_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_]\w*|\.?\d[\w.]*(?:(?<=[eE])[-+]\d+)?|::|->|[^\s\w]')
_WORD = re.compile(r"[A-Za-z_]\w*$")
_CLOSE = {"(": ")", "[": "]", "{": "}"}


def tokens(text):
    return _TOKEN.findall(text)


def clean(text):
    """C++ without comments and preprocessor lines."""
    keep = lambda match: match.group(0) if match.group(0)[0] in "\"'" else " "
    text = re.sub(r'"(?:\\.|[^"\\\n])*"|/\*.*?\*/|//(?:\\\n|[^\n])*', keep, text, flags=re.S)
    # These macros between declarations have no trailing semicolon.
    text = re.sub(r"(?m)^[ \t]*(?:CV_ENUM_FLAGS|__CV_ENUM_FLAGS_BITWISE_AND)\(.*\)$", "", text)
    return re.sub(r"(?m)^[ \t]*#(?:\\\n|[^\n])*", "", text)


def end(words, start):
    """The index of the bracket that closes the one at `start`."""
    stack = []
    for i in range(start, len(words)):
        if words[i] in _CLOSE:
            stack.append(_CLOSE[words[i]])
        elif stack and words[i] == stack[-1]:
            stack.pop()
            if not stack:
                return i
    raise ValueError("unbalanced: " + " ".join(words[start:start + 20]))


def split(words, types=True):
    """Splits at the top-level commas. `<` is a bracket only before a default value."""
    parts, current, depth, angle, default = [], [], 0, 0, False
    for word in words:
        depth += (word in "([{") - (word in ")]}") if len(word) == 1 else 0
        default = default or (word == "=" and depth == 0)
        if types and not default:
            angle += (word == "<") - (word == ">")
        if word == "," and depth == 0 and angle == 0:
            parts.append(current)
            current, default = [], False
        else:
            current.append(word)
    return parts + [current] if current else parts


def parameter(words):
    default = ""
    if "=" in words:
        at = words.index("=")
        words, default = words[:at], " ".join(words[at + 1:])
    if "[" in words:
        words = words[:words.index("[")] + ["*"] + words[words.index("["):][:0]
        words = [w for w in words if w != "*"][:-1] + ["*"] + [w for w in words if w != "*"][-1:]
    named = len(words) > 1 and _WORD.match(words[-1]) and words[-2] != "::" and \
        not (len(words) == 2 and words[0] in ("const", "unsigned"))
    return Parameter(words[:-1] if named else words, words[-1] if named else "", default)


class Headers:
    def __init__(self, paths):
        self.functions = {}       # "cv::Mat::copyTo" -> [[Parameter]]
        self.fields = {}          # "cv::KeyPoint" -> {name: type}
        self.bases = {}
        self.enums = []           # (qualified name, scoped, constant names in declaration order)
        for path in paths:
            self._scan(tokens(clean(path.read_text(errors="replace"))), [])

    def _scan(self, words, scope, template=False):
        start = i = 0
        public = True
        while i < len(words):
            word = words[i]
            if word in ("(", "["):
                i = end(words, i) + 1
            elif word == ";":
                self._declare(words[start:i], scope)
                start = i = i + 1
            elif word == ":" and words[i - 1] in ("public", "private", "protected"):
                public = words[i - 1] == "public"
                start = i = i + 1
            elif word == "{":
                close = end(words, i)
                head, body = words[start:i], words[i + 1:close]
                kind = next((w for w in head if w in ("namespace", "class", "struct", "union", "enum", "extern", "(", "=")), "")
                if kind == "namespace":
                    names = [] if "inline" in head else [w for w in head[head.index(kind) + 1:] if _WORD.match(w)]
                    self._scan(body, scope + names)
                elif kind == "extern" and "(" not in head:
                    self._scan(body, scope)
                elif kind in ("class", "struct", "union"):
                    self._class(head[head.index(kind) + 1:], body, scope, template or "template" in head)
                elif kind == "enum" and public and not template:
                    self._enum(head[head.index(kind) + 1:], body, scope)
                elif kind != "enum":
                    self._declare(head, scope)
                i = close + 1
                # `enum { … } name;` and `class { … };` end with a semicolon, a function body does not.
                if kind in ("class", "struct", "union", "enum", "="):
                    while i < len(words) and words[i] != ";":
                        i += 1
                    i += 1
                start = i
            else:
                i += 1

    def _enum(self, head, body, scope):
        if ":" in head:
            head = head[:head.index(":")]
        name = head[-1] if head else "<unnamed>"
        # Internal sentinels, two OpenCV 4 compatibility aliases and two build-only DNN backends.
        internal = {"CV__LAST_TEST_OP", "CV__CAP_PROP_LATEST", "CV__VIDEOWRITER_PROP_LATEST",
                    "CAP_PROP_GIGA_FRAME_HEIGH_MAX", "CAP_PROP_GIGA_FRAME_SENS_HEIGH",
                    "DNN_BACKEND_INFERENCE_ENGINE_NGRAPH", "DNN_BACKEND_INFERENCE_ENGINE_NN_BUILDER_2019"}
        constants = tuple(p[0] for p in split(body, types=False) if p and p[0] not in internal)
        self.enums.append((".".join(scope + [name]), bool(head and head[0] in ("class", "struct")), constants))

    def _class(self, head, body, scope, template):
        colon = head.index(":") if ":" in head else len(head)
        names = [w for w in head[:colon] if _WORD.match(w) and w != "final"]
        if "<" in head[:colon] or not names:
            return
        name = "::".join(scope + names[-1:])
        self.bases.setdefault(name, []).extend(
            "".join(w for w in base if w not in ("public", "virtual", "private", "protected"))
            for base in split(head[colon + 1:]))
        self.fields.setdefault(name, {})
        self._scan(body, scope + names[-1:], template)

    def _declare(self, words, scope):
        # Fisheye re-exports each calibration flag as its own anonymous group.
        if words[:3] == ["using", "cv", "::"] and len(words) == 4 and words[3].startswith("CALIB_"):
            self.enums.append((".".join(scope + ["<unnamed>"]), False, (words[3],)))
        # CV_EXPORTS_AS(name) and CV_WRAP_MAPPABLE(...) look like calls.
        i, plain = 0, []
        while i < len(words):
            if re.match(r"CV_[A-Z_]+$", words[i]) and words[i + 1:i + 2] == ["("] and i + 2 < len(words):
                i = end(words, i + 1) + 1
            else:
                plain.append(words[i])
                i += 1
        name = "::".join(scope)
        if "(" in plain and plain.index("(") > 0:
            at = plain.index("(")
            if plain[at - 1] == "operator":
                at = at + 2
            function = plain[at - 1] if plain[at - 1] != ")" else "operator ()"
            if plain[at:at + 1] == ["("]:
                given = [parameter(p) for p in split(plain[at + 1:end(plain, at)]) if p != ["void"]]
                self.functions.setdefault(f"{name}::{function}", []).append(given)
        elif name in self.fields and plain and plain[0] not in ("using", "typedef", "friend", "template", "static"):
            first = split(plain)
            for part in first:
                field = parameter(part if part is first[0] else first[0][:-1] + part)
                self.fields[name][field.name] = field.type

    def overloads(self, name):
        """The declarations of a function or method, also in base classes."""
        found = list(self.functions.get(name, []))
        scope, _, simple = name.rpartition("::")
        for base in self.bases.get(scope, []):
            parts = scope.split("::")
            for length in range(len(parts) - 1, -1, -1):
                outer = "::".join(parts[:length] + [base])
                if outer in self.bases:
                    found += self.overloads(f"{outer}::{simple}")
                    break
        return found
