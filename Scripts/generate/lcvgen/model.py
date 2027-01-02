"""Decides what the Swift API looks like. The emitters only write down what is planned here."""

import ast
import fnmatch
import functools
import json
import re
from collections import Counter
from dataclasses import dataclass, field, replace

from . import naming, types
from .defaults import translate
from .headers import Argument, Function
from .types import ClassInfo, EnumInfo, Type, Unsupported, ValueField, ValueInfo, c_name

# OpenCV modules, each after the ones it uses.
MODULE_ORDER = ["core", "flann", "imgproc", "geometry", "features", "imgcodecs", "videoio", "calib",
                "dnn", "objdetect", "stereo", "ptcloud", "photo", "video", "stitching"]


@dataclass
class Param:
    name: str                 # argument name in C, C++ and the overrides
    type: Type
    mode: str                 # I, O or IO
    label: str = ""           # "_" when the argument has no label
    default: str = None       # Swift expression
    fallback: str = None      # C++ expression used when Swift passes nil
    nullable: bool = False    # an array or object that may be left out
    pointer: bool = False     # the C++ output is a pointer
    ownership: str = ""       # borrow, retain, clone or inout for an object's matrix input
    fixed: str = None         # C++ expression for an argument that Swift does not have
    unwritten: str = ""       # an output that OpenCV can fill only in part: "updates" or "zeroed"
    layout: str = ""          # contiguous rows or a row of three-channel points
    swift_name: str = ""      # spelling for unnamed parameters and irregular names in Swift only

    @property
    def swift(self):
        return self.swift_name or naming.parameter(self.name)

    @property
    def swift_type(self):
        optional = self.fallback is not None or (self.nullable and self.mode == "I")
        return self.type.swift + ("?" if optional else "")


@dataclass
class Call:
    """One C function and its Swift method."""
    source: object
    owner: object             # ClassInfo, ValueInfo or None
    name: str                 # Swift name
    c: str
    params: list
    result: Type = None
    constructor: bool = False
    fluent: bool = False      # returns self
    variant: int = 0
    initial_guess: bool = False
    empty_on_failure: tuple = ()  # unseeded outputs without a defined value when the call returns false
    requires_filesystem: bool = False
    override: bool = False
    overridden: bool = False
    internal: bool = False
    accessor: str = ""       # get or set for a CV_PROP field of a reference type
    item: object = None
    checks: tuple = ()       # preconditions not checked by the C++ implementation
    state: dict = field(default_factory=dict)  # statements around the checks and the native call
    api_note: dict = None    # verified behavior or corrected parameter descriptions
    documentation: str = ""  # Swift description when the header describes another language

    @property
    def static(self):
        return self.owner is None or self.source.static

    @property
    def mutating(self):
        return isinstance(self.owner, ValueInfo) and not (self.static or self.constructor or self.source.const)

    @property
    def inputs(self):
        return [p for p in self.params if p.fixed is None and p.mode != "O"]

    @property
    def outputs(self):
        return [p for p in self.params if p.fixed is None and p.mode == "O"]

    @property
    def mats(self):
        """Outputs that can reuse an existing matrix."""
        returned = [Param("result", self.result, "O")] if self.result and self.result.is_mat else []
        return returned + [p for p in self.outputs if p.type.is_mat]

    def forms(self):
        """The Swift methods of this function, each as a list of (label, type, has a default)."""
        optional = [p for p in self.inputs if p.mode == "IO" and p.nullable]
        for without in ([True, False] if optional else [False]):
            arguments = [(p.label, ("inout " if p.mode == "IO" else "") + p.swift_type.rstrip("?"),
                          p.default is not None) for p in self.inputs
                         if not (without and p in optional)]
            yield arguments
            if self.mats:
                yield arguments + [("into" if i == 0 else p.swift, "inout Mat", False)
                                   for i, p in enumerate(self.mats)]


@dataclass
class Item:
    """One line of the coverage report."""
    kind: str                 # function, class, enum or property
    module: str
    name: str
    state: str                # available, excluded or missing
    reason: str = ""


_TEST_HELPER = "OpenCV binding test helper. Available to LegoCV tests only"


def _once(name, pairs):
    """A merge can repeat a key, and JSON would silently drop the first value."""
    repeated = [key for key, count in Counter(key for key, _ in pairs).items() if count > 1 and not key.startswith("//")]
    if repeated:
        raise SystemExit(f"error: {name} has {sorted(repeated)} twice")
    return dict(pairs)


class Overrides:
    """The decisions that the headers cannot answer. README.md describes the keys."""

    _TABLES = ("exclude", "rename", "arguments", "variants", "modes", "returns", "enums", "classes",
               "constants", "values", "prefixes", "unnamed", "argument_names", "omit", "import_enums", "mat_inputs",
               "inputs", "updates", "zeroed", "checks", "field_defaults", "combined", "defaults", "initial_guesses",
               "parameter_names", "mat_layouts", "required", "nullable", "state", "api_notes", "documentation")
    _LISTS = ("memberwise", "keeps_alive", "internal", "readonly", "default_constructors", "requires_filesystem")
    _MEMBERS = ("arguments", "modes", "mat_inputs", "field_defaults", "defaults", "parameter_names", "mat_layouts")
    _NAMES = ("inputs", "omit", "updates", "zeroed", "prefixes", "required", "nullable")

    def __init__(self, folder):
        for key in self._TABLES:
            setattr(self, key, {})
        for key in self._LISTS:
            setattr(self, key, [])
        self.used = set()
        for path in sorted(folder.glob("*.json")):
            for key, value in json.loads(path.read_text(), object_pairs_hook=functools.partial(_once, path.name)).items():
                if key in self._LISTS:
                    if not isinstance(value, list):
                        raise SystemExit(f"error: {path.name} needs a list for {key}")
                    getattr(self, key).extend(value)
                elif key in self._TABLES:
                    if not isinstance(value, dict):
                        raise SystemExit(f"error: {path.name} needs a table for {key}")
                    repeated = set(value) & set(getattr(self, key))
                    if repeated:
                        raise SystemExit(f"error: {path.name} repeats {sorted(repeated)} in {key}")
                    getattr(self, key).update(value)
                elif not key.startswith("//"):
                    raise SystemExit(f"error: {path.name} has the unknown key {key!r}")

    def excluded(self, name):
        for pattern, reason in self.exclude.items():
            if fnmatch.fnmatchcase(name, pattern.replace("[", "[[]")):
                self.used.add(("exclude", pattern))
                return reason
        return None

    def get(self, table, name, default=None):
        if name in getattr(self, table):
            self.used.add((table, name))
            return getattr(self, table)[name]
        return default

    def member(self, table, name, key, default=None):
        """Track the keys actually used, including arguments that apply to just one overload."""
        entries = self.get(table, name, ())
        if key not in entries:
            return default
        self.used.add((table, name, key))
        return entries[key] if isinstance(entries, dict) else True

    def listed(self, table, name):
        """Whether a list names `name`, possibly with a pattern."""
        patterns = [p for p in getattr(self, table) if fnmatch.fnmatchcase(name, p)]
        self.used.update((table, p) for p in patterns)
        return bool(patterns)

    def validate(self):
        """Reject malformed records before planning uses their contents."""
        for table in self._MEMBERS:
            for name, entries in getattr(self, table).items():
                if not isinstance(entries, dict) or not entries:
                    raise SystemExit(f"error: {table}: {name} needs a nonempty table")
                for key, value in entries.items():
                    if table == "field_defaults" and value is None:
                        continue
                    if not isinstance(value, str) or not value.strip() or (table == "modes" and value not in ("I", "O", "IO")):
                        raise SystemExit(f"error: {table}: {name}: {key} has invalid value {value!r}")
        for table in self._NAMES + ("checks",):
            for name, entries in getattr(self, table).items():
                if not isinstance(entries, list) or not entries or not all(isinstance(s, str) and s.strip() for s in entries):
                    raise SystemExit(f"error: {table}: {name} needs a nonempty list of strings")
                if len(set(entries)) != len(entries):
                    raise SystemExit(f"error: {table}: {name} has a duplicate entry")
        for name, phases in self.state.items():
            if not isinstance(phases, dict) or not phases or set(phases) - {"let", "before", "after"}:
                raise SystemExit(f"error: state: {name} needs let, before or after, got {phases!r}")
            for phase, lines in phases.items():
                if not isinstance(lines, list) or not lines or not all(isinstance(s, str) and s.strip() for s in lines):
                    raise SystemExit(f"error: state: {name}: {phase} needs a nonempty list of statements")
        for name, variants in self.variants.items():
            if not isinstance(variants, list) or not variants or not all(
                    isinstance(v, dict) and all((key != "$name" and t is None) or (isinstance(t, str) and t)
                                                for key, t in v.items()) for v in variants):
                raise SystemExit(f"error: variants: {name} needs a list of argument types")
        for name, guess in self.initial_guesses.items():
            if not isinstance(guess, dict) or set(guess) - {"empty_on_failure"} != {"flag", "outputs"} or \
                    not isinstance(guess.get("empty_on_failure", False), bool) or not isinstance(guess["flag"], str) or \
                    not isinstance(guess["outputs"], list) or not all(isinstance(s, str) for s in guess["outputs"]):
                raise SystemExit(f"error: initial_guesses: {name} needs a flag and a list of outputs, got {guess!r}")
        for name, doc in self.documentation.items():
            if not isinstance(doc, str) or not doc.strip():
                raise SystemExit(f"error: documentation: {name} needs a nonempty description")
        for name, note in self.api_notes.items():
            if not isinstance(note, dict) or set(note) - {"parameters"} != {"text"} or \
                    not isinstance(note["text"], str) or not note["text"].strip() or \
                    not isinstance(note.get("parameters", {}), dict) or \
                    not all(isinstance(v, str) and v.strip() for v in note.get("parameters", {}).values()):
                raise SystemExit(f"error: api_notes: {name} has invalid documentation: {note!r}")
        keys = {"memberwise": {"fields"}, "vector": {"shape", "element"},
                "matrix": {"shape", "element", "access"}, "handwritten": set()}
        for name, info in self.values.items():
            style = info.get("style") if isinstance(info, dict) else None
            if not isinstance(style, str) or style not in keys or set(info) - {"doc", "style"} != keys[style]:
                raise SystemExit(f"error: values: {name} has an invalid style or fields: {info!r}")
            if "shape" in info:
                shape = info["shape"]
                if not isinstance(shape, list) or len(shape) != (1 if style == "vector" else 2) or not all(
                        type(n) is int and n > 0 for n in shape):
                    raise SystemExit(f"error: values: {name} has invalid shape {shape!r}")
            if "fields" in info:
                fields = info["fields"]
                if not isinstance(fields, list) or not fields or not all(
                        isinstance(f, list) and len(f) >= 2 and f[2:] in ([], ["int"]) and
                        all(isinstance(s, str) and s for s in f) for f in fields):
                    raise SystemExit(f"error: values: {name} has invalid fields {fields!r}")

    def check_used(self):
        """A decision that matches nothing has a typo, or OpenCV changed what it was made for."""
        unused = []
        for table in self._TABLES + self._LISTS:
            for key in getattr(self, table):
                if (table, key) not in self.used and not key.startswith("//"):
                    unused.append(f"{table}: {key}")
        for table in self._MEMBERS + self._NAMES + ("variants",):
            for key, given in getattr(self, table).items():
                names = {n for item in (given if table == "variants" else [given]) for n in item}
                unused += [f"{table}: {key}: {n}" for n in sorted(names) if (table, key, n) not in self.used]
        for name, guess in self.initial_guesses.items():
            if ("initial_guesses", name, guess["flag"]) not in self.used:
                unused.append(f"initial_guesses: {name}: {guess['flag']}")
        if unused:
            raise SystemExit("error: these overrides have no effect:" + "".join(f"\n  {item}" for item in unused))


class Model:
    def __init__(self, headers, overrides, generated):
        self.headers, self.overrides = headers, overrides
        overrides.validate()
        self.generated = [m for m in MODULE_ORDER if m in generated]
        self.full = set(self.generated) == {c.module for c in headers.functions}
        self.items = []
        self.excluded_constants = []
        self.notes = []              # (module, text) about declarations that are only partly covered
        self.inferred = []           # (module, function, argument, enum, where it was found)
        self.enums, self.classes, self.values = {}, {}, {}
        self.calls = {m: [] for m in self.generated}
        self.top_level = []
        self._mangled = {}
        self._evaluated = {}
        self._make_names()
        self._make_enums()
        self._make_types()
        self._plan()
        if self.full:
            self.overrides.check_used()

    # Names

    def _make_names(self):
        self.input_enums, self._declared = [], {}
        for enum in self.headers.enums:
            declared = enum.name
            if enum.name.endswith("<unnamed>") and enum.constants:
                first = enum.constants[0].name
                scope = enum.name.rsplit(".", 1)[0]
                given = self.overrides.get("unnamed", f"{scope}.{first}") or self.overrides.get("unnamed", first)
                if given:
                    enum = replace(enum, name=f"{scope}.{given}", named_here=True)
            combined = self.overrides.get("combined", enum.name)
            if combined:
                enum = replace(enum, name=combined)
                self._declared[id(enum)] = declared
            self.input_enums.append(enum)
        self.enum_names = {e.name for e in self.input_enums}
        exported = {c.name for c in self.headers.classes}
        self.spaces = {n for n in self.headers.namespaces if n.startswith("cv") and "<" not in n}
        self.exported = exported

    def swift_path(self, dotted):
        """cv.aruco.Board -> CV.aruco.Board, cv.ORB -> ORB, cv.Range -> CV.Range."""
        parts = dotted.split(".")
        space = 1
        while space < len(parts) and ".".join(parts[:space + 1]) in self.spaces:
            space += 1
        names = parts[space:]
        if len(names) > 1 and dotted in self.enum_names and names[-1].isupper():
            names[-1] = names[-1].capitalize()     # NaryEltwiseLayer.OPERATION
        for i, name in enumerate(names):
            if name in ("Type", "Protocol"):     # X.Type means something else in Swift
                names[i] = (names[i - 1] if i else "") + name
        path = ["CV"] + parts[1:space] if space > 1 or not names or names[0] in naming.TAKEN else []
        return ".".join(path + names)

    # Enums

    def _evaluate(self, enum, constant):
        """The value of a constant. The generated C++ checks it against the real one."""
        key = (enum.name, constant.name)
        if key in self._evaluated:
            return self._evaluated[key]
        expression = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", constant.expression)
        expression = re.sub(r"\(int\)", "", expression)
        names = {}
        for word in sorted(set(re.findall(r"\b(?:\w+::)*[A-Za-z_]\w*", expression))):
            simple = word.rsplit("::", 1)[-1]
            same = [(enum, c) for c in enum.constants if c.name == simple and c is not constant]
            other = same or [(e, c) for e in self.input_enums for c in e.constants if c.name == simple]
            if other:
                names[word] = self._evaluate(*other[0])
            elif simple in self.headers.macros:
                names[word] = self.headers.macros[simple]
            else:
                raise Unsupported(f"the value of {constant.name} depends on {word}")
        for word in sorted(names, key=len, reverse=True):
            expression = re.sub(rf"(?<![\w:]){re.escape(word)}(?!\w)", f"({names[word]})", expression)
        value = _integer(ast.parse(expression.strip(), mode="eval").body)
        self._evaluated[key] = value
        return value

    def _make_enums(self):
        for enum in self.input_enums:
            module = self.overrides.get("import_enums", enum.name)
            if enum.module in self.generated:
                module = enum.module
            if module not in self.generated:
                continue
            reason = self.overrides.excluded(enum.name)
            first = enum.constants[0].name if enum.constants else ""
            reason = reason or self.overrides.excluded(f"{enum.name}:{first}")
            declared = self._declared.get(id(enum))      # another enum gets these constants
            item = Item("enum", enum.module, f"{enum.name} ({first}, …)" if "<" in enum.name else declared or enum.name,
                        "available")
            self.items.append(item)
            if reason:
                item.state, item.reason = "excluded", reason
                continue
            if enum.name.endswith("<unnamed>"):
                raise SystemExit(f"error: choose a Swift enum name for {first} in unnamed")
            kind = self.overrides.get("enums", enum.name)
            if kind not in ("enum", "options"):
                raise SystemExit(f"error: classify {enum.name} in overrides/{enum.module}.json (enums) "
                                 "as enum or options")
            # Keep count sentinels in the parsed headers for expression evaluation,
            # but do not present them as valid choices to Swift callers.
            constants = []
            for constant in enum.constants:
                key = f"{enum.name}.{constant.name}"
                reason = self.overrides.excluded(key)
                if reason:
                    self.excluded_constants.append((key, reason))
                else:
                    constants.append(replace(constant, doc=self.overrides.get("documentation", key, constant.doc)))
            enum = replace(enum, constants=constants, doc=self.overrides.get("documentation", enum.name, enum.doc))
            existing = self.enums.get(enum.name)
            if existing:
                # The fisheye header declares each flag as a separate anonymous enum.
                named_here = enum.named_here and existing.source.named_here
                if not ((declared or named_here) and enum.header == existing.source.header):
                    raise SystemExit(f"error: duplicate enum {enum.name}")
                enum = replace(enum, constants=existing.source.constants + enum.constants)
            try:
                values = {c.name: self._evaluate(enum, c) for c in enum.constants}
            except (Unsupported, SyntaxError, NameError) as error:
                item.state, item.reason = "missing", str(error)
                continue
            info = existing or EnumInfo(enum, self.swift_path(enum.name), kind == "options", module)
            info.source = enum
            names = self._case_names(enum)
            seen = {}
            for constant in enum.constants:
                name, value = names[constant.name], values[constant.name]
                if name in seen:
                    if seen[name][1] != value:
                        raise SystemExit(f"error: {enum.name} has two constants called {name}")
                    seen[name][2].append(constant)
                else:
                    seen[name] = (name, value, [constant])
                info.by_constant[constant.name] = name
            if {"other", "self", "init", "allCases", "rawValue"} & set(seen):
                raise SystemExit(f"error: {enum.name} needs a name in overrides: {sorted(seen)}")
            info.cases = list(seen.values())
            if not existing:
                self.enums[enum.name] = info
                self._remember(enum.name, info)

    def _case_names(self, enum):
        prefixes = self.overrides.get("prefixes", enum.name, ())
        for constant in enum.constants:
            for prefix in prefixes:
                if constant.name.startswith(prefix):
                    self.overrides.used.add(("prefixes", enum.name, prefix))
                    break
        names = naming.constant_names([c.name for c in enum.constants], prefixes)
        for constant in enum.constants:
            given = self.overrides.get("constants", f"{enum.name}.{constant.name}")
            if given:
                names[constant.name] = given
        return names

    # Types

    def _remember(self, dotted, info):
        """Lets the parser's spelling find a type: A::B is written A_B in an argument."""
        parts = dotted.split(".")[1:]
        for start in range(len(parts)):
            self._mangled.setdefault("_".join(parts[start:]), []).append((dotted, info))

    def _find(self, name, scope):
        found = self._mangled.get(name, [])
        if len(found) > 1:
            parts = scope.split(".")
            for length in range(len(parts), 0, -1):
                here = [f for f in found if f[0] == ".".join(parts[:length]) + "." + name.replace("_", ".")]
                if here:
                    return here[0][1]
            raise Unsupported(f"{name} could be {' or '.join(f[0] for f in found)}")
        return found[0][1] if found else None

    def type(self, name, scope, as_int=False):
        """The type behind hdr_parser's spelling, as seen from a class or namespace."""
        name = types._ALIASES.get(name.strip(), name.strip())
        if name.startswith("Ptr_"):
            name = "Ptr_" + types._ALIASES.get(name[4:], name[4:])
        if name in ("Mat", "UMat"):
            return types.mat(name)
        if name == "String":
            return types.text()
        if name == "NativeByteArray":
            return types.text(swift="[UInt8]")
        if name == "bool" and as_int:
            # Keep the header's int in the C interface even when Swift offers a switch.
            return replace(types.number("int"), swift="Bool", throws=False)
        if name in types._NUMBERS:
            return types.number(name)
        if name == "Depth?":
            return types.depth(True)
        if name == "Depth":
            return types.depth(False)
        if name == "MatType":
            return types.mat_type()
        if name.startswith("vector_"):
            element = self.type(name[len("vector_"):], scope, as_int=as_int)
            # VideoCapture is copyable and waitAny takes a const vector by value type.
            if element.kind == "object" and element.cpp != "cv::VideoCapture":
                raise Unsupported(f"a list of {element.cpp} objects held by value")
            if element.cpp in ("size_t", "int64_t", "bool"):
                raise Unsupported(f"a list of {element.cpp}")
            return types.array(element)
        if name == "Ptr_float":
            return Type("floatref", "cv::Ptr<float>", "float", "Float", "Float")
        pointer = name.startswith("Ptr_")
        found = self._find(name[len("Ptr_"):] if pointer else name, scope)
        if found is None:
            short = (name[len("Ptr_"):] if pointer else name).split("_")[-1]
            for declared in self.headers.classes + self.input_enums:
                if declared.name.rsplit(".", 1)[-1] == short and declared.module not in self.generated:
                    raise Unsupported(f"{declared.name} belongs to {declared.module}, which is not generated yet")
            raise Unsupported(f"the type {name}")
        if isinstance(found, EnumInfo):
            return found.type(as_int)
        if isinstance(found, ValueInfo):
            if pointer:
                raise Unsupported(f"a shared pointer to the struct {found.name}")
            return found.type()
        return found.type(pointer)

    def _is_value(self, c):
        kind = self.overrides.get("classes", c.name)
        if kind:
            return kind == "value"
        return bool(c.simple and c.properties and not c.base and all(p.writable for p in c.properties))

    def _make_types(self):
        for name, given in self.overrides.values.items():
            self.overrides.used.add(("values", name))
            dotted = f"cv.{name}"
            source = next((c for c in self.headers.classes if c.name == dotted), None)
            info = ValueInfo(dotted, f"cv::{name}", self.swift_path(dotted), c_name("core", dotted), "core",
                             "opencv2/core.hpp", doc=given.get("doc", ""), style=given["style"],
                             shape=tuple(given.get("shape", ())), source=source)
            self.values[dotted] = info
            self._remember(dotted, info)
        planned = []
        for c in self.headers.classes:
            if c.module not in self.generated or c.name in self.values:
                if c.module in self.generated:
                    self.items.append(Item("class", c.module, c.name, "available"))
                continue
            item = Item("class", c.module, c.name, "available")
            self.items.append(item)
            reason = self.overrides.excluded(c.name)
            if reason:
                item.state, item.reason = "excluded", reason
                continue
            c = replace(c, doc=self.overrides.get("documentation", c.name, c.doc))
            if self._is_value(c):
                defaults = self.overrides.get("field_defaults", c.name)
                if defaults:
                    def field_default(p):
                        key = p.name if p.name in defaults or p.default else "*"
                        return self.overrides.member("field_defaults", c.name, key, p.default)
                    c = replace(c, properties=[replace(p, default=field_default(p)) for p in c.properties])
                style = "memberwise" if self.overrides.listed("memberwise", c.name) else "wrapped"
                info = ValueInfo(c.name, c.name.replace(".", "::"), self.swift_path(c.name),
                                 c_name(c.module, c.name), c.module, c.header, doc=c.doc, style=style, source=c)
                self.values[c.name] = info
            else:
                info = ClassInfo(c, self.swift_path(c.name), keeps_alive=self.overrides.listed("keeps_alive", c.name))
                self.classes[c.name] = info
            planned.append((c, info, item))
            self._remember(c.name, info)
        for name, info in list(self.classes.items()):
            if info.source.base:
                base = self.classes.get(info.source.base) or self.classes.get("cv." + info.source.base)
                if base:
                    info.base, base.derived = base, True
                elif info.source.base in self.exported:
                    self._drop(name, f"its base class {info.source.base} is not generated")
        for name, given in self.overrides.values.items():
            info = self.values[f"cv.{name}"]
            count = 1
            for size in info.shape:
                count *= size
            if info.shape:
                element = types.number(given["element"])
                info.fields = [ValueField(f"v{i}", element, f"{given.get('access', '')}[{i}]") for i in range(count)]
            else:
                info.fields = [ValueField(f[0], self.type(f[1], f"cv.{name}", as_int=len(f) > 2 and f[2] == "int"),
                                          f".{f[0]}") for f in given.get("fields", [])]
        for c, info, item in planned:
            if isinstance(info, ValueInfo):
                try:
                    info.fields = [
                        ValueField(self.overrides.member("parameter_names", c.name, p.name, naming.parameter(p.name)),
                                   self._argument_type(c, p, c.name), f".{p.name}",
                                   self.overrides.get("documentation", f"{c.name}.{p.name}", p.doc))
                        for p in c.properties]
                except Unsupported as error:
                    item.state, item.reason = "missing", f"a field needs {error}"
                    self._drop(c.name, item.reason)
        changed = True
        while changed:
            changed = False
            for info in self.values.values():
                plain = info.style != "handwritten" and all(
                    f.type.plain and f.type.kind not in ("mat", "object", "pointer") for f in info.fields)
                if info.plain != plain:
                    info.plain, changed = plain, True
                for f in info.fields:
                    if f.type.kind == "value":
                        f.type.plain = f.type.of.plain

    def _drop(self, dotted, reason):
        self.classes.pop(dotted, None)
        self.values.pop(dotted, None)
        for found in self._mangled.values():
            found[:] = [f for f in found if f[0] != dotted]
        for item in self.items:
            if item.kind == "class" and item.name == dotted:
                item.state, item.reason = "missing", reason

    # Arguments

    def _enum_from_text(self, name, scope):
        try:
            found = self._find(name.replace("::", "_").removeprefix("cv_"), scope)
        except Unsupported:
            return None
        return found if isinstance(found, EnumInfo) else None

    def _infer(self, function_name, argument, default, doc, scope, module):
        """The enum behind an `int` argument: from its default value, or from `#Name` in its text."""
        words = [w.strip().strip("()").rsplit("::", 1)[-1] for w in re.split(r"[|+]", default or "") if w.strip()]
        found = {id(e): e for e in self.enums.values() for w in words if w in e.by_constant}
        if len(found) == 1 and words:
            enum = next(iter(found.values()))
            self.inferred.append((module, function_name, argument, enum.swift, "default"))
            return enum
        mentioned = {}
        for name in re.findall(r"(?:#|@ref\s+|\bcv::)([A-Z][\w:]*)", doc or ""):
            enum = self._enum_from_text(name, scope)
            if enum:
                mentioned[id(enum)] = enum
        if len(mentioned) == 1:
            enum = next(iter(mentioned.values()))
            self.inferred.append((module, function_name, argument, enum.swift, "documentation"))
            return enum
        return None

    def _named_enums(self, doc):
        """The enums that a text names, or whose constants it names, with words that can't mean anything else."""
        words = set(re.findall(r"\b(?:[A-Z][a-z]+[A-Z]\w*|[A-Z][A-Za-z0-9]*_\w+)\b", doc or ""))
        return sorted({e.swift for name, e in self.enums.items()
                       if name.rsplit(".", 1)[-1] in words or words & set(e.by_constant)})

    def _argument_type(self, source, argument, scope, doc="", given=None):
        """The type of an argument or a field, after overrides and inference."""
        name = naming.argument(argument.name)
        given = given or self.overrides.member("arguments", source.name, name)
        declared = argument.type
        if given is None and declared == "int":
            common = self.overrides.get("argument_names", name)
            if common:
                given = common
                if common == "Depth" and argument.default == "-1":
                    given = "Depth?"
            else:
                enum = self._infer(source.name, name, argument.default, doc or getattr(argument, "doc", ""),
                                   scope, source.module)
                if enum:
                    return enum.type(as_int=True)
                named = self._named_enums(doc or getattr(argument, "doc", ""))
                if named:
                    raise SystemExit(f"error: {source.name} takes {name} as int, and its documentation names "
                                     f"{', '.join(named)}. Choose the type in overrides/{source.module}.json "
                                     "(arguments), or int if it is a number")
        try:
            return self.type(given or declared, scope, as_int=declared in ("int", "vector_int"))
        except Unsupported as error:
            if given and self.full:
                raise SystemExit(f"error: {source.name}: {name} has unsupported override {given}: {error}") from error
            raise

    def _param(self, function, argument, scope, docs, variant):
        name = naming.argument(argument.name)
        mode = self.overrides.member("modes", function.name, name, argument.mode)
        unreviewed = argument.writable and mode == "I" and not self.overrides.member("inputs", function.name, name)
        use_default = name in variant and variant[name] is None
        if use_default or self.overrides.member("omit", function.name, name):
            if not argument.default:
                raise SystemExit(f"error: {function.name} omits {name}, which has no default")
            if not use_default:  # Other variants still expose the parameter.
                self.notes.append((function.module, f"`{function.name}` uses the default `{argument.default}` "
                                                    f"for `{name}` ({argument.type})"))
            return Param(name, None, "I", fixed=argument.default)
        declared, pointer = argument.type, False
        if function.name == "cv.MatShape.erase" and declared == "int*":
            return Param("index", types.number("int"), "I")
        if declared.endswith("*"):
            if mode == "I":
                if argument.default in ("0", "nullptr"):
                    self.notes.append((function.module, f"`{function.name}` has no argument `{name}` ({declared})"))
                    return Param(name, None, "I", fixed=argument.default)
                raise Unsupported(f"the C pointer {declared} {name}")
            pointer = True
            argument = type(argument)(declared[:-1], argument.name, argument.default, mode)
        try:
            type_ = self._argument_type(function, argument, scope, docs.get(argument.name, ""), variant.get(name))
        except Unsupported as error:
            if mode == "I" and argument.default:
                self.notes.append((function.module, f"`{function.name}` has no argument `{name}`: {error}"))
                return Param(name, None, "I", fixed=argument.default)
            raise
        if unreviewed and type_.kind != "object":    # Swift passes the same object, so it sees every change
            raise SystemExit(f"error: {function.name} takes {name} as a non-const reference. Read the implementation "
                             f"and list it in overrides/{function.module}.json, in modes or, if it is only read, inputs")
        param = Param(name, type_, mode, pointer=pointer)
        param.swift_name = self.overrides.member("parameter_names", function.name, name, "")
        param.layout = self.overrides.member("mat_layouts", function.name, name, "")
        if param.layout and (mode != "I" or not type_.is_mat or param.layout not in ("contiguous", "triples")):
            raise SystemExit(f"error: invalid input matrix layout for {function.name}, {name}")
        signature = _signature(function)
        for table in ("updates", "zeroed"):
            key = signature if signature in getattr(self.overrides, table) else function.name
            if self.overrides.member(table, key, name):
                modes = ("O", "IO") if table == "updates" else ("O",)
                if mode not in modes or not type_.is_mat:
                    raise SystemExit(f"error: {table} lists {name} of {function.name}, which is not an output matrix")
                if param.unwritten:
                    raise SystemExit(f"error: {function.name}: {name} is listed in both updates and zeroed")
                param.unwritten = table
        default = self.overrides.member("defaults", function.name, name) if mode != "O" else None
        if self.overrides.member("required", function.name, name):
            if default or not argument.default or mode != "I":
                raise SystemExit(f"error: {function.name} requires {name}, which is not an optional input")
        elif default or argument.default and mode != "O":
            try:
                self._set_default(param, (default or argument.default).strip())
            except Unsupported as error:
                if default:
                    raise SystemExit(f"error: defaults: {function.name}: {name}: {error}") from error
                raise
        elif argument.default and type_.is_mat:
            param.nullable = True
        if self.overrides.member("nullable", function.name, name):
            # A shorter overload can already handle omission. Keep the label on the form taking nil.
            if mode != "I" or not (type_.is_mat or type_.is_mat_list) or param.nullable:
                raise SystemExit(f"error: nullable: {function.name}: {name} needs a non-optional matrix or matrix list")
            param.nullable = True
            if param.default == "[]":
                param.default = "nil"
        if type_.kind == "floatref" and mode != "IO":
            raise Unsupported("cv::Ptr<float>")
        if mode == "IO" and type_.kind not in ("mat", "list", "value", "floatref"):
            raise Unsupported(f"{type_.cpp} that is both input and output")
        return param

    def _set_default(self, param, default):
        empty = re.match(r"^(cv::)?(Mat|UMat|noArray|vector_Mat|InputArray)\(\)$", default)
        if param.type.kind in ("mat", "object", "pointer", "floatref"):
            if param.type.kind in ("mat", "floatref") or re.match(r"^(cv::|std::)?Ptr<.*>\(\)$", default):
                if param.type.is_mat and not empty:
                    raise Unsupported(f"a matrix that defaults to {default}")
                param.nullable, param.default = True, "nil"
            else:
                param.fallback, param.default = default, "nil"
            if param.mode == "IO":
                param.default = None
            return
        if param.type.kind == "list" and empty:
            if param.mode == "IO":
                param.nullable = True
            else:
                param.default = "[]"
            return
        value = translate(default, param.type)
        if param.mode == "IO":
            raise Unsupported(f"a default for the in/out argument {param.name}")
        if param.type.kind == "value" and param.type.of.source and any(
                f.owner == param.type.of.name and f.is_constructor for f in self.headers.functions):
            value = None  # a throwing initializer cannot be a Swift default
        if value is not None:
            param.default = value
        else:
            param.default, param.fallback = "nil", default

    # Functions

    def _plan(self):
        names = {}
        for function in self.headers.functions:
            if function.module not in self.generated:
                continue
            item = Item("function", function.module, _signature(function, typed=True), "available")
            self.items.append(item)
            reason = self.overrides.excluded(function.name) or self.overrides.excluded(_signature(function))
            owner_reason = function.owner and self.overrides.excluded(function.owner)
            if reason or owner_reason:
                item.state, item.reason = "excluded", reason or owner_reason
                continue
            try:
                calls = self._calls(function, names)
            except Unsupported as error:
                item.state, item.reason = "missing", str(error)
                continue
            for call in calls:
                call.item = item
                self.calls[function.module].append(call)
                if call.owner:
                    call.owner.functions.append(call)
        # These public constructors are absent from the wrapped header inventory.
        # Value types also keep their Swift memberwise initializer.
        for qualified in self.overrides.default_constructors:
            info = self.classes.get(qualified) or self.values.get(qualified)
            if info is None:
                continue
            if any(call.constructor for call in info.functions):
                raise SystemExit(f"error: {qualified} already has a wrapped constructor")
            self.overrides.used.add(("default_constructors", qualified))
            name = qualified + "." + qualified.rsplit(".", 1)[-1]
            cls = info.source
            init = Function(cls.module, cls.header, name, "", "", [], "", False, False, False, owner=qualified)
            call, = self._calls(init, names)
            info.functions.insert(0, call)
            self.calls[cls.module].append(call)
        for c in self.classes.values():
            if c.cpp == "cv::detail::SphericalProjector":
                # No wrapped constructor. The mapping methods need both the scale
                # and the camera arrays populated by ProjectorBase::setCameraParams.
                cls = c.source
                args = [Argument(t, n, "", "I") for t, n in (("float", "scale"), ("Mat", "K"), ("Mat", "R"))]
                init = Function(cls.module, cls.header, cls.name + ".SphericalProjector", "", "", args,
                                "Initializes the spherical projector with its scale, camera matrix and rotation.",
                                False, False, False, owner=cls.name)
                call, = self._calls(init, names)
                c.functions.append(call)
                self.calls[cls.module].append(call)
            for p in c.source.properties:
                item = Item("property", c.source.module, f"{c.source.name}.{p.name}", "available")
                self.items.append(item)
                try:
                    field_type = self._argument_type(c.source, p, c.source.name)
                except Unsupported as error:
                    item.state, item.reason = "missing", str(error)
                    continue
                self._accessor(c, p, field_type, item, "get")
                if p.writable:
                    self._accessor(c, p, field_type, item, "set")
        self._resolve_conflicts()
        self._resolve_inheritance()
        for calls in self.calls.values():
            for call in calls:
                self._matrix_inputs(call)
                call.state = (self.overrides.get("state", _signature(call.source)) or
                              self.overrides.get("state", call.source.name, {}))
                self._check_operands(call)
                if call.internal:
                    call.item.state, call.item.reason = "excluded", _TEST_HELPER
        for item in self.items:
            if item.state == "available" and item.kind != "function" and self.overrides.listed("internal", item.name):
                item.state, item.reason = "excluded", _TEST_HELPER

    def _matrix_inputs(self, call):
        """Require a decision for each overload. Even an InputArray can be written by OpenCV."""
        signature = _signature(call.source, typed=True)
        if not call.owner and not (call.result and call.result.kind in ("object", "pointer")):
            # A few free functions write through a nominal InputArray.
            if signature not in self.overrides.mat_inputs:
                return
        for p in call.inputs:
            if not p.type.contains_mat:
                continue
            if call.accessor == "set":
                p.ownership = "clone"
                continue
            p.ownership = self.overrides.member("mat_inputs", signature, p.name)
            allowed = ("inout",) if p.mode == "IO" else ("borrow", "retain", "clone")
            if p.ownership not in allowed:
                raise SystemExit(f"error: review {signature} argument {p.name} in "
                                 f"overrides/{call.source.module}.json (mat_inputs, choose {', '.join(allowed)})")

    @staticmethod
    def _check_operands(call):
        """A guard shared across overloads must refer to arguments and locals present in each one."""
        if not call.checks and not call.state:
            return
        args = [p for p in call.params if p.fixed is None]
        available = {"arg_" + p.name for p in args}
        available.update("value_" + p.name for p in args if p.layout)
        available.update("value_" + p.name for p in args if not p.type.is_mat and
                         (p.mode != "I" or p.type.kind in ("value", "list")))
        handles = {}
        if isinstance(call.owner, ClassInfo) and not call.static and not call.constructor:
            handles["instance"] = call.owner
        for phase in ("let", "checks", "before", "after"):
            lines = call.checks if phase == "checks" else call.state.get(phase, ())
            if phase == "after":
                if call.constructor or (call.result and not call.fluent and not call.result.is_mat):
                    available.update(("returned", "out_result"))
                if call.constructor and isinstance(call.owner, ClassInfo):
                    handles["out_result"] = call.owner
                elif call.result and not call.fluent and call.result.kind in ("object", "pointer"):
                    handles["out_result"] = call.result.of
            text = "\n".join(lines)
            unknown = set(re.findall(r"\b(?:(?:arg|value)_\w+|returned|out_result)\b", text)) - available
            spelled = re.sub(r"\(\s*\*\s*(\w+)\s*\)\s*\.", r"\1->", text)
            for handle, member in re.findall(r"\b(instance|out_result)\s*->\s*(\w+)", spelled):
                if handle not in handles or member not in {"object", *handles[handle].state_fields}:
                    unknown.add(f"{handle}->{member}")
            if unknown:
                table = "checks" if phase == "checks" else f"state.{phase}"
                raise SystemExit(f"error: {table}: {_signature(call.source)} has no {', '.join(sorted(unknown))}")

    def _accessor(self, cls, prop, type_, item, operation):
        # A throwing Swift property cannot have a setter. Expose both operations as methods.
        name = operation + prop.name[:1].upper() + prop.name[1:]
        getter = operation == "get"
        arguments = [] if getter else [Argument(prop.type, "value", "", "I")]
        source = Function(cls.source.module, cls.source.header, item.name, "", prop.type if getter else "void",
                          arguments, prop.doc, False, getter, False, owner=cls.source.name)
        params = [] if getter else [Param("value", type_, "I", label="_")]
        call = Call(source, cls, name, c_name(cls.source.module, item.name) + "_" + operation,
                    params, result=type_ if getter else None, accessor=operation, item=item)
        self.calls[cls.source.module].append(call)
        cls.functions.append(call)

    def _calls(self, function, names):
        from .docs import parameter_docs
        if function.phantom:
            raise Unsupported("it only exists in OpenCV's Python module")
        owner = None
        if function.owner:
            owner = self.classes.get(function.owner) or self.values.get(function.owner)
            if owner is None:
                raise Unsupported(f"the class {function.owner} is not available")
        if self.overrides.listed("readonly", function.name):
            function = replace(function, const=True)
        scope = function.owner or function.name.rsplit(".", 1)[0]
        docs = parameter_docs(function.doc)
        # Keep the original text for enum inference and deprecation checks.
        description = (self.overrides.get("documentation", _signature(function)) or
                       self.overrides.get("documentation", function.name, ""))
        if description:
            extra = set(parameter_docs(description)) - {a.name for a in function.arguments}
            if extra:
                raise SystemExit(f"error: documentation: {_signature(function)} has no {sorted(extra)}")
        variants = self.overrides.get("variants", function.name)
        if variants is None:
            operands = [naming.argument(a.name) for a in function.arguments if a.operand and a.type == "Mat"]
            variants = [{}]
            if "src2" in operands:
                variants.append({"src2": "Scalar"})
                if "src1" in operands:
                    variants.append({"src1": "Scalar"})
        known = {naming.argument(a.name) for a in function.arguments}
        result, plans = [], set()
        for variant in variants:
            variant_name = variant.get("$name")
            variant = {k: v for k, v in variant.items() if k in known}
            self.overrides.used.update(("variants", function.name, name) for name in variant)
            if tuple(sorted(variant.items())) in plans:
                continue        # written for another overload
            plans.add(tuple(sorted(variant.items())))
            if variant_name:
                self.overrides.used.add(("variants", function.name, "$name"))
            params = [self._param(function, a, scope, docs, variant) for a in function.arguments]
            call = Call(function, owner, variant_name or self._name(function), "", params, variant=len(result),
                        documentation=description)
            call.api_note = self.overrides.get("api_notes", function.name)
            if call.api_note:
                extra = set(call.api_note.get("parameters", {})) - known
                if extra:
                    raise SystemExit(f"error: unknown parameters in api_notes for {function.name}: {sorted(extra)}")
            call.requires_filesystem = self.overrides.listed("requires_filesystem", function.name)
            call.internal = self.overrides.listed("internal", function.name)
            call.checks = self.overrides.get("checks", _signature(function)) or self.overrides.get("checks", function.name, ())
            call.constructor = function.is_constructor
            if not call.constructor and function.returns not in ("", "void"):
                given = self.overrides.get("returns", function.name)
                if given and given.startswith("Ptr_") and given.endswith("?"):
                    pointer = self.type(given[:-1], scope)
                    call.result = replace(pointer, swift=pointer.swift + "?")
                else:
                    call.result = self.type(given or function.returns, scope, as_int=function.returns == "int")
                if call.result.kind == "object" and not (function.static or function.const) and owner \
                        and isinstance(owner, ClassInfo) and call.result.of in _ancestors(owner):
                    call.fluent = True
            self._label(call)
            base = c_name(function.module, function.name)
            if call.constructor:
                base = c_name(function.module, function.owner) + "_new"
            elif "operator" in base:
                base = c_name(function.module, f"{function.owner}.{function.alias}")
            names[base] = names.get(base, 0) + 1
            call.c = base if names[base] == 1 else f"{base}_{names[base]}"
            # Some outputs are also inputs when a flag is true. Let supplying the input select that mode.
            guesses = self.overrides.get("initial_guesses", function.name)
            if guesses and guesses["flag"] in known:
                flag = guesses["flag"]
                self.overrides.used.add(("initial_guesses", function.name, flag))
                initial = set(guesses["outputs"])
                if flag not in {p.name for p in call.inputs if p.type.swift == "Bool" and p.default == "false"}:
                    raise SystemExit(f"error: {function.name} needs a boolean input defaulting to false for {flag}")
                if not initial or not initial <= {p.name for p in call.outputs if p.type.kind in ("mat", "list")}:
                    raise SystemExit(f"error: {function.name} needs matrix or vector outputs for {sorted(initial)}")
                call.params = [replace(p, fixed="false") if p.name == flag else p for p in params]
                seeded = [replace(p, fixed="true") if p.name == flag else
                          replace(p, mode="IO", unwritten="") if p.name in initial else p for p in params]
                guess = replace(call, c=call.c + "_guess", params=seeded, initial_guess=True, variant=1)
                self._label(guess)
                result.extend([call, guess])
            else:
                result.append(call)
            # This also covers overloads without the flag, such as solvePnPRansac with UsacParams.
            if guesses and guesses.get("empty_on_failure"):
                initial = set(guesses["outputs"])
                if not call.result or call.result.cpp != "bool" or not initial <= {p.name for p in call.mats}:
                    raise SystemExit(f"error: {function.name} needs a boolean result and matrix outputs for empty_on_failure")
                call.empty_on_failure = tuple(p for p in call.mats if p.name in initial)
        return result

    def _name(self, function):
        given = self.overrides.get("rename", function.name) or self.overrides.get("rename", _signature(function))
        name = given or function.simple_name
        return name if re.match(r"^\w+$", name) else function.alias

    def _label(self, call):
        inputs = call.inputs
        for index, param in enumerate(inputs):
            bare = index == 0 and param.default is None and not call.constructor
            param.label = "_" if bare else param.swift
        if len(inputs) > 1 and not call.constructor and inputs[1].default is None:
            # Unnamed parameters called arg1 and arg2 need not be a pair.
            first = re.match(r"(\w*?)1$", inputs[0].swift_name or inputs[0].name)
            second = re.match(r"(\w*?)2$", inputs[1].swift_name or inputs[1].name)
            if first and second and first.group(1) == second.group(1) and inputs[0].mode == inputs[1].mode == "I":
                inputs[1].label = "_"

    def _resolve_conflicts(self):
        """Overloads that one Swift call could both mean get OpenCV's other name for them."""
        scopes = {}
        for module in self.generated:
            for call in self.calls[module]:
                scope = call.owner.swift if call.owner else self.swift_path(call.source.name.rsplit(".", 1)[0])
                scopes.setdefault((scope, call.static, call.constructor), []).append(call)
        for (scope, _, _), calls in scopes.items():
            for _ in range(3):
                clash = None
                for i, first in enumerate(calls):
                    for second in calls[i + 1:]:
                        if first.name == second.name and first.source is not second.source and any(
                                _overlap(tuple(a), tuple(b)) for a in first.forms() for b in second.forms()):
                            clash = clash or []
                            clash.append((first, second))
                if not clash:
                    break
                for first, second in clash:
                    if first.name != second.name:
                        continue
                    target = next((c for c in (first, second)
                                   if c.source.alias and c.name != c.source.alias), None)
                    if target:
                        for call in calls:
                            if call.source is target.source:
                                call.name = target.source.alias
                    elif second.item.state == "available":
                        second.item.state = "missing"
                        second.item.reason = f"in Swift it is the same call as {_signature(first.source, typed=True)}"
                        self._remove(second)
                        calls[:] = [c for c in calls if c.source is not second.source]

    def _remove(self, call):
        for calls in [self.calls[call.source.module]] + ([call.owner.functions] if call.owner else []):
            calls[:] = [c for c in calls if c.source is not call.source]

    def _resolve_inheritance(self):
        for info in self.classes.values():
            for call in list(info.functions):
                if call.constructor:
                    continue
                for ancestor in _ancestors(info)[1:]:
                    same = next((c for c in ancestor.functions if c.name == call.name and not c.constructor
                                 and c.static == call.static and list(c.forms()) == list(call.forms())), None)
                    if not same:
                        continue
                    if same.source.virtual and not call.static:
                        call.item.reason = f"inherited from {ancestor.source.name}"
                        self._remove(call)
                    else:
                        call.override, same.overridden = True, True
                    break


def _ancestors(info):
    result = []
    while info:
        result.append(info)
        info = info.base
    return result


@functools.lru_cache(maxsize=None)
def _overlap(first, second):
    """Whether one Swift call fits both argument lists, leaving out defaults where needed."""
    if not first and not second:
        return True
    if first and second and first[0][:2] == second[0][:2] and _overlap(first[1:], second[1:]):
        return True
    return bool(first and first[0][2] and _overlap(first[1:], second)) or \
        bool(second and second[0][2] and _overlap(first, second[1:]))


def _signature(function, typed=False):
    args = [(a.type + " " if typed else "") + naming.argument(a.name) for a in function.arguments]
    return f"{function.name}({', '.join(args)})"


def _integer(node):
    """Only integer operations used by OpenCV constants are accepted."""
    import operator
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.BitOr: operator.or_, ast.BitAnd: operator.and_, ast.BitXor: operator.xor,
              ast.LShift: operator.lshift, ast.RShift: operator.rshift}
    unary = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Invert: operator.invert}
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in unary:
        return unary[type(node.op)](_integer(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in binary:
        result = binary[type(node.op)](_integer(node.left), _integer(node.right))
        # OpenCV shifts signed int literals into the sign bit for some video flags.
        if isinstance(node.op, ast.LShift) and (1 << 31) <= result < (1 << 32):
            result -= 1 << 32
        return result
    raise Unsupported("an unsupported integer expression")
