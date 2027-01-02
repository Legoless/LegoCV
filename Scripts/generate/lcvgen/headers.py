"""Turns hdr_parser declarations into plain records, and adds what the parser leaves out.

hdr_parser drops the documentation of enum constants and fields, so it is read from the
header text here.
"""

import re
from dataclasses import dataclass, field

from . import inventory

# What OpenCV's own binding generators define (cmake/OpenCVBindingsPreprocessorDefinitions.cmake),
# plus the few names that our build decides.
_DEFINITIONS = {
    "__OPENCV_BUILD": 0, "__cplusplus": 201703, "CV_CXX11": 1,
    "EIGEN_WORLD_VERSION": 0, "EIGEN_MAJOR_VERSION": 0, "EIGEN_MINOR_VERSION": 0,
    "OPENCV_HAVE_FILESYSTEM_SUPPORT": 1, "OPENCV_BINDINGS_PARSER": 1,
    "CV_ENABLE_UNROLLED": 0, "CV__EXCEPTION_PTR": 0, "CV_NEON": 0, "CV_SSE2": 0, "CV_VSX": 0,
    "TBB_INTERFACE_VERSION": 0, "OPENCV_SUPPORTS_FP_DENORMALS_HINT": 0, "CERES_FOUND": 0,
    "CV_LOG_STRIP_LEVEL": 0,
}


@dataclass
class Argument:
    type: str          # hdr_parser's spelling, for example "vector_Point2f"
    name: str
    default: str       # C++ expression, "" when there is none
    mode: str          # "I", "O" or "IO"
    operand: bool = False   # "/AOS": an array or a scalar in the arithmetic functions
    writable: bool = False  # a non-const reference, which can be an output that OpenCV did not mark


@dataclass
class Function:
    module: str
    header: str
    name: str          # dotted, for example "cv.CLAHE.apply"
    alias: str
    returns: str
    arguments: list
    doc: str
    static: bool
    const: bool
    virtual: bool
    owner: str = ""    # dotted name of the class, "" for a free function
    phantom: bool = False

    @property
    def simple_name(self):
        return self.name.rsplit(".", 1)[-1]

    @property
    def is_constructor(self):
        return bool(self.owner) and self.simple_name == self.owner.rsplit(".", 1)[-1]


@dataclass
class Property:
    type: str
    name: str
    default: str
    writable: bool
    doc: str = ""


@dataclass
class Class:
    module: str
    header: str
    name: str
    base: str
    simple: bool       # copied by value (CV_EXPORTS_W_SIMPLE and friends)
    properties: list
    doc: str
    wrapped: bool = True


@dataclass
class Constant:
    name: str
    expression: str
    doc: str = ""


@dataclass
class Enum:
    module: str
    header: str
    name: str          # dotted; ends in "<unnamed>" when it has no name
    scoped: bool       # enum class / enum struct
    constants: list = field(default_factory=list)
    doc: str = ""
    named_here: bool = False


def _complete(parser_class):
    """hdr_parser takes `CV_PROP_RW Scalar a = Scalar()` for an unmarked function, and drops it.
    It does the same with the two getters of CharucoBoard that are marked CV_PROP."""

    class Parser(parser_class):
        # miniflann.hpp exports the parameter classes without wrapper marks.
        # Use the normal parser for their public members, including defaults.
        flann_params = False

        def parse_stmt(self, stmt, end_token, mat="Mat", docstring=""):
            if self.flann_params and re.match(r"struct CV_EXPORTS \w*Params\b", stmt):
                stmt = stmt.replace("CV_EXPORTS ", "CV_EXPORTS_W ", 1)
            return super().parse_stmt(stmt, end_token, mat, docstring)

        def parse_arg(self, arg_str, argno):
            type_, name, modifiers, argno = super().parse_arg(arg_str, argno)
            if "/Ref" in modifiers and not re.match(r"\s*(?:CV_\w+\s+)*const\b|\s*InputArray", arg_str):
                modifiers.append("/Writable")
            return type_, name, modifiers, argno

        def parse_func_decl(self, decl_str, mat="Mat", docstring=""):
            if self.flann_params and self.block_stack[-1][self.BLOCK_NAME].endswith("Params"):
                decl_str = "CV_WRAP " + decl_str
            declared, _, default = decl_str.partition("=")
            if "CV_PROP" not in declared:
                return super().parse_func_decl(decl_str, mat=mat, docstring=docstring)
            if "(" in declared:
                return super().parse_func_decl(decl_str.replace("CV_PROP", "CV_WRAP"), mat=mat, docstring=docstring)
            type_, name, _, _ = self.parse_arg(declared.replace("CV_PROP_RW", "").replace("CV_PROP", ""), -1)
            owner = self.block_stack[-1][self.CLASS_DECL]
            owner[3].append([type_, name, default.strip(), ["/RW"] if "CV_PROP_RW" in declared else []])
            return []

    return Parser


class Headers:
    """Every declaration of the requested modules."""

    def __init__(self, parser_module, source, pin, modules, module_headers):
        self.functions, self.classes, self.enums = [], [], []
        self.namespaces = {"cv"}
        self.includes = {}
        self.macros = {"INT_MAX": (1 << 31) - 1}
        core = source / "modules/core/include/opencv2/core"
        for name in ("hal/interface.h", "utils/logger.defines.hpp"):
            text = (core / name).read_text(encoding="utf-8")
            for key, value in re.findall(r"^#define[ \t]+(CV_\w+)[ \t]+(-?\d+)\b", text, re.M):
                self.macros[key] = int(value)
        major, minor, patch = pin.version.split(".")[:3]
        revision = int(re.match(r"\d+", patch).group())
        self.version = int(major), int(minor), revision
        definitions = dict(_DEFINITIONS, CV_VERSION_MAJOR=int(major), CV_VERSION_MINOR=int(minor),
                           CV_VERSION_PATCH=revision, CV_VERSION_REVISION=revision,
                           OPENCV_ABI_COMPATIBILITY=int(major) * 100)
        definitions.update({k: v for k, v in self.macros.items() if k.startswith("CV_LOG_LEVEL_")})
        definitions.update({f"HAVE_OPENCV_{m.upper()}": 1 for m in modules})
        parser_class = _complete(parser_module.CppHeaderParser)
        for module in modules:
            self.includes[module] = []
            for path, include in module_headers(source, module):
                parser = parser_class(preprocessor_definitions=dict(definitions))
                parser.flann_params = include == "opencv2/flann/miniflann.hpp"
                declarations = parser.parse(str(path))
                self.namespaces.update(parser.namespaces)
                if declarations:
                    self.includes[module].append(include)
                text = path.read_text(encoding="utf-8")
                for declaration in declarations:
                    self._add(module, include, declaration, text)
            if module == "flann":
                include = "opencv2/flann/defines.h"
                path = source / "modules/flann/include" / include
                parser = parser_class(preprocessor_definitions=dict(definitions))
                for decl in parser.parse(str(path)):
                    if decl[0] in ("enum cvflann.flann_algorithm_t", "enum cvflann.flann_distance_t",
                                   "enum cvflann.flann_centers_init_t"):
                        self._add(module, include, decl, path.read_text(encoding="utf-8"))
        self._find_owners()
        inventory.check(source, modules, self.functions, self.classes)

    def _add(self, module, header, declaration, text):
        name = declaration[0]
        doc = declaration[5] or ""
        kind, _, rest = name.partition(" ")
        if kind == "enum":
            scoped = rest.split(" ")[0] in ("class", "struct")
            full = rest.split(" ")[-1]
            body_docs, enum_doc = _enum_docs(text, full.rsplit(".", 1)[-1])
            constants = [Constant(c[0].split(".")[-1], c[1], body_docs.get(c[0].split(".")[-1], ""))
                         for c in declaration[3]]
            self.enums.append(Enum(module, header, full, scoped, constants, enum_doc))
        elif kind in ("class", "struct"):
            flags = declaration[2]
            base = declaration[1].lstrip(": ").split(",")[0].strip().replace("::", ".")
            docs = _field_docs(text, rest.rsplit(".", 1)[-1])
            properties = [Property(p[0], p[1], p[2].strip(), "/RW" in p[3], docs.get(p[1], ""))
                          for p in declaration[3]]
            wrapped = not (module == "flann" and rest.endswith("Params"))
            self.classes.append(Class(module, header, rest, base,
                                      "/Simple" in flags or "/Map" in flags, properties, doc, wrapped))
        else:
            flags = declaration[2]
            alias = next((f[1:] for f in flags if f.startswith("=")), "")
            arguments = []
            for type_, argument, default, modifiers in declaration[3]:
                mode = "IO" if "/IO" in modifiers else "O" if "/O" in modifiers else "I"
                arguments.append(Argument(type_, argument, default, mode, "/AOS" in modifiers,
                                          "/Writable" in modifiers))
            self.functions.append(Function(
                module, header, name, alias, declaration[1] or "", arguments, doc,
                "/S" in flags, "/C" in flags, "/V" in flags,
                phantom=any(f.startswith(("/phantom", "/mappable")) for f in flags)))

    def _find_owners(self):
        classes = {c.name for c in self.classes}
        for function in self.functions:
            scope = function.name.rsplit(".", 1)[0]
            if scope in classes:
                function.owner = scope
            elif scope not in self.namespaces:
                function.owner = scope     # a class that is not exported itself


def _clean(comment):
    lines = []
    for line in comment.strip().splitlines():
        line = line.strip()
        line = re.sub(r"^(/\*\*<?|/\*!<?|//!<?|///<?|//)\s?", "", line)
        line = re.sub(r"\s*\*/$", "", line)
        line = re.sub(r"^\*\s?", "", line)
        lines.append(line)
    return "\n".join(lines).strip()


_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)


def _tokens(body):
    """Splits text into ("comment", text) and ("code", text) pieces, in order."""
    position = 0
    for match in _COMMENT.finditer(body):
        if match.start() > position:
            yield "code", body[position:match.start()]
        yield "comment", match.group()
        position = match.end()
    yield "code", body[position:]


def _documented(comment):
    return comment.startswith(("/**", "/*!", "//!", "///"))


def _enum_docs(text, name):
    """Documentation of an enum and of its constants: ({constant: text}, text)."""
    if name == "<unnamed>":
        return {}, ""
    match = re.search(r"((?:/\*(?:(?!\*/).)*\*/|(?:[ \t]*//[!/][^\n]*\n)+)\s*)?"
                      r"enum\s+(?:class\s+|struct\s+)?(?:CV_EXPORTS\w*\s+)?" + re.escape(name)
                      + r"\s*(?::[^{;]*)?\{(.*?)\}\s*;", text, re.S)
    if not match:
        return {}, ""
    leading = match.group(1) or ""
    enum_doc = _clean(leading) if _documented(leading.strip()) and "@addtogroup" not in leading else ""
    docs, pending, last = {}, "", None
    for kind, piece in _tokens(match.group(2)):
        if kind == "comment":
            if not _documented(piece):
                continue
            if re.match(r"(/\*\*|/\*!|//!|///)<", piece):
                if last:
                    docs[last] = (docs.get(last, "") + "\n" + _clean(piece)).strip()
            else:
                pending = (pending + "\n" + _clean(piece)).strip()
        else:
            for word in re.finditer(r"(?:^|,)\s*([A-Za-z_]\w*)", re.sub(r"\([^()]*\)", "", piece)):
                last = word.group(1)
                if pending:
                    docs[last], pending = pending, ""
    return docs, enum_doc


def _field_docs(text, name):
    """Documentation of the CV_PROP fields of a class: {field: text}."""
    match = re.search(r"(?:class|struct)\s+CV_EXPORTS\w*(?:\([^)]*\))?\s+" + re.escape(name)
                      + r"\b[^;{]*\{(.*?)\n\s*\};", text, re.S)
    if not match:
        return {}
    docs, pending, last = {}, "", []
    for kind, piece in _tokens(match.group(1)):
        if kind == "comment":
            if not _documented(piece):
                continue
            if re.match(r"(/\*\*|/\*!|//!|///)<", piece):
                for field_name in last:
                    docs[field_name] = (docs.get(field_name, "") + "\n" + _clean(piece)).strip()
            else:
                pending = (pending + "\n" + _clean(piece)).strip()
        elif piece.strip():
            last = []
            for line in piece.split(";"):
                found = re.match(r"\s*CV_PROP(?:_RW)?\s+[\w:<>, ]*?[\s>](\w+(?:\s*,\s*\w+)*)\s*(?:=.*)?$",
                                 line, re.S)
                if found:
                    last = [n.strip() for n in found.group(1).split(",")]
                    if pending:
                        docs.update({n: pending for n in last})
                if line.strip():
                    pending = ""
    return docs
