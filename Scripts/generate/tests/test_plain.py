"""Compares the generated code with a second reading of OpenCV's headers. See plain.py."""

import json
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tests")]

from lcvgen import source          # only to find the checkout
import plain

_C = re.compile(r"^lcv_status (lcv_\w+)\((.*?)\) noexcept \{\n  return lcv::guard\(\[&\] \{\n(.*?)^  \}\);\n\}", re.S | re.M)
_CALL = re.compile(r"^ +(?:auto (?:&&)?returned = |lcv::assign\(\w+, |lcv::returnsItself<[\w:]+>\()?(?:lcv::ref<(?P<cls>[\w:]+)>\(instance\)\.(?P<method>\w+|operator ?\(\))|"
                   r"self\.(?P<value>\w+)|cv::makePtr<(?P<made>[\w:]+)>|(?P<function>cv::[\w:]+))\(", re.M)
_SCALARS = {"double": "double", "float": "float", "int": "int32_t", "bool": "bool", "size_t": "size_t",
            "int64": "int64_t", "int64_t": "int64_t", "uchar": "uint8_t", "unsigned": "uint32_t"}


def key(name):
    return name.replace("_", "").lower()


def words(text):
    """A default without scopes and with one spelling for numbers, to compare two of them."""
    result = []
    for word in plain.tokens(text):
        if word == "::":
            result.pop()
            continue
        if re.match(r"\.?\d", word):
            number = re.fullmatch(r"([\d.]+(?:[eE][-+]?\d+)?)[fFuUlL]*", word)
            word = str(float(number.group(1))) if number else word
        result.append(word)
    return result


def parameters(text):
    """(name, type, default) of each parameter of a Swift function."""
    result = []
    for part in plain.split(plain.tokens(text), types=False):
        colon = part.index(":")
        rest = part[colon + 1:]
        at = rest.index("=") if "=" in rest else len(rest)
        result.append((part[colon - 1].strip("`"), "".join(rest[:at]), " ".join(rest[at + 1:])))
    return result


class Call:
    def __init__(self, name, prototype, body):
        self.name, self.body = name, body
        self.prototype = [(p.rsplit(" ", 1)[0] + "*" * p.rsplit(" ", 1)[1].count("*"), p.rsplit(" ", 1)[1].lstrip("*"))
                          for p in prototype.split(", ") if p != "void"]
        self.match = _CALL.search(body)
        self.arguments, self.target, self.parameters = [], "", None
        if not self.match:
            return
        text = plain.tokens(body[self.match.end() - 1:])
        self.arguments = plain.split(text[1:plain.end(text, 0)], types=False)
        found = self.match.groupdict()
        if found["cls"]:
            self.target = f"{found['cls']}::{found['method']}"
        elif found["value"]:
            self.target = re.search(r"auto self = lcv::in<([\w:]+)>", body).group(1) + "::" + found["value"]
        else:
            self.target = found["made"] or found["function"]

    def names(self, index):
        return {key(w.partition("_")[2]) for w in self.arguments[index] if w.startswith(("arg_", "value_"))}


class SwiftFunction:
    def __init__(self, text, start, c_name, arguments):
        declared = [m for m in re.finditer(r"\n( *)(?:[a-z@]+ )*(?:func (\S+?)|init)\(", text[max(0, start - 9000):start])][-1]
        offset = max(0, start - 9000) + declared.end() - 1
        depth = 0
        for close in range(offset, start):
            depth += (text[close] == "(") - (text[close] == ")")
            if not depth:
                break
        self.name, self.c_name = declared.group(2) or "init", c_name
        self.parameters = parameters(text[offset + 1:close])
        self.body = text[close:text.index(f"\n{declared.group(1)}}}\n", start)]
        self.arguments = [a.strip(" &") for a in arguments.split(", ")] if arguments else []


class PlainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modules = source.find_source(source.Pin()) / "modules"
        cls.headers = plain.Headers(p for m in source.Pin().modules for p in sorted((modules / m / "include").rglob("*.h*")))
        cls.cpp = {c.name: c for p in sorted((ROOT / "Sources/CLegoCV/Generated").glob("*.cpp"))
                   for c in (Call(*groups) for groups in _C.findall(p.read_text()))}
        cls.swift = "\n".join(p.read_text() for p in sorted((ROOT / "Sources/LegoCV/Generated").glob("*.swift")))
        cls.overrides = [json.loads(p.read_text()) for p in sorted((HERE / "overrides").glob("*.json"))]
        cls.swift_names = {target.replace(".", "::"): names for overrides in cls.overrides
                           for target, names in overrides.get("parameter_names", {}).items()}
        cls.functions = [SwiftFunction(cls.swift, m.start(), *m.groups())
                         for m in re.finditer(r"check\((lcv_\w+)\((.*?)\)\)\n", cls.swift)]
        interface = (ROOT / "Sources/CLegoCV/include/Generated/lcv_generated.h").read_text()
        cls.handles = set(re.findall(r"typedef struct (\w+) \1;", interface))
        cls.calls = [c for c in cls.cpp.values() if c.match]
        cls.unknown = []
        for call in cls.calls:
            call.parameters = cls.declaration(call)
            if call.parameters is None:
                cls.unknown.append(call)

    @classmethod
    def expected_default(cls, call, parameter):
        """Check the exact expression where an override deliberately changes a C++ default."""
        target = call.target.replace("::", ".")
        if call.target in cls.headers.fields:
            target += "." + target.rpartition(".")[2]
        for table in cls.overrides:
            guess = table.get("initial_guesses", {}).get(target)
            if guess and guess["flag"] == parameter.name and call.name.endswith("_guess"):
                return "true"
            defaults = table.get("defaults", {}).get(target, {})
            if parameter.name in defaults:
                return defaults[parameter.name]
        return parameter.default

    @classmethod
    def declaration(cls, call):
        """The overload that a call means: the same names in the same order, and types that fit best."""
        overloads = cls.headers.overloads(call.target)
        if call.target in cls.headers.fields:          # a constructor
            overloads = cls.headers.overloads(call.target + "::" + call.target.rpartition("::")[2]) + [[]]
        given, found = call.arguments, []
        for declared in overloads:
            declared = [p._replace(name=p.name or f"arg{i + 1}") for i, p in enumerate(declared)]
            if len(given) <= len(declared) and all(p.default for p in declared[len(given):]) and all(
                    key(p.name) in call.names(i) or not call.names(i) and words(" ".join(given[i])) == words(cls.expected_default(call, p))
                    for i, p in enumerate(declared[:len(given)])):
                found.append(declared)
        return min(found, key=lambda declared: len(cls.differences(call, declared)), default=None)

    @classmethod
    def differences(cls, call, declared):
        """Parameters that the C function reads, writes or converts in another way than the headers say."""
        prototype = {key(name.removeprefix("arg_")): type_ for type_, name in call.prototype}
        result = []
        for parameter in declared:
            type_ = prototype.get(key(parameter.name))
            if type_ is None or type_.rstrip("* ") in cls.handles:
                continue
            marks = " ".join(parameter.type)
            written = "const" not in parameter.type and not marks.startswith("InputArray") and \
                bool(re.search("OutputArray|CV_(IN_)?OUT|&", marks))
            if written != (type_.endswith("*") and "const" not in type_) and not (
                    cls.reviewed("modes", call, parameter.name) or cls.reviewed("inputs", call, parameter.name)):
                result.append(f"{parameter.name}: {marks} became {type_}")
            scalar = [w for w in parameter.type if w not in ("const", "&") and not w.startswith("CV_")]
            expected = _SCALARS.get(scalar[0]) if len(scalar) == 1 else None
            if expected and type_.removeprefix("const ").rstrip("* ") != expected and \
                    not (expected == "int32_t" and type_ == "lcv_type"):
                result.append(f"{parameter.name}: {marks} became {type_}")
        return result

    @classmethod
    def reviewed(cls, table, call, name):
        """Whether an override says that the headers are wrong about a parameter."""
        target = call.target.replace("::", ".")
        return any(name in names for overrides in cls.overrides for function, names in overrides.get(table, {}).items()
                   if function == target or function.startswith(target + "("))

    @classmethod
    def swift_key(cls, call, name):
        """Only explicit parameter renames may change the spelling beyond case and underscores."""
        target = call.target
        if target in cls.headers.fields:  # Constructor overrides include the constructor's name.
            target += "::" + target.rpartition("::")[2]
        return key(cls.swift_names.get(target, {}).get(name, name))

    def test_arguments_are_passed_in_the_order_of_the_headers(self):
        self.assertGreater(len(self.calls), 1700)
        unknown = {c.name: [" ".join(a) for a in c.arguments] for c in self.unknown}
        unknown.pop("lcv_core_MatShape_erase")         # takes an index instead of an iterator
        self.assertEqual(unknown, {})

    def test_swift_passes_arguments_in_the_order_of_the_c_functions(self):
        self.assertGreater(len(self.functions), 1800)
        for function in self.functions:
            given = [key(a) for a in function.arguments]
            call = self.cpp[function.c_name]
            expected = [self.swift_key(call, name.removeprefix("arg_")) for _, name in call.prototype]
            plain_names = [key(n) for n, _, _ in function.parameters]
            with self.subTest(function.c_name):
                self.assertEqual(len(given), len(expected))
                self.assertEqual([g.removeprefix("arg") if g not in plain_names else g for g in given],
                                 ["nil" if g == "nil" else e for g, e in zip(given, expected)])
            names = {n for n, _, _ in function.parameters}
            for local, value in re.findall(r"(?:let|var) _arg_(\w+) = (.*)", function.body) + \
                    [(b, a) for a, b in re.findall(r"try (\w+)\S* \{ _arg_(\w+) throws", function.body)]:
                used = {w for w in re.findall(r"(?<![.\w])\w+", value) if w in names}
                with self.subTest(function.c_name, local=local):
                    self.assertLessEqual({key(w) for w in used}, {key(local)})
            for results in re.findall(r"return \((\w+: .*)\)\n", function.body):
                for result in plain.split(plain.tokens(results), types=False):
                    names = {re.sub("^(arg|out)", "", key(w)) for w in result[1:] if re.match(r"_(arg|out|result)", w)}
                    with self.subTest(function.c_name, result=result[0]):
                        self.assertEqual(names, {key(result[0])})

    def test_directions_and_number_types_are_those_of_the_headers(self):
        found = {c.name: self.differences(c, c.parameters) for c in self.calls if c.parameters is not None}
        self.assertEqual({name: differences for name, differences in found.items() if differences}, {})

    def test_defaults_are_those_of_the_headers(self):
        constants = {}         # ("BorderTypes", "constant") -> {"BORDER_CONSTANT", "0"}
        for body in re.findall(r"(?:enum|struct) \w+: OpenCV(?:Enum|Options), Bridged \{.*?\n *\}\n\}?", self.swift, re.S):
            name = re.search(r"\w+(?=:)", body).group()
            for listed, case in re.findall(r"/// ((?:`\w+`(?:, )?)+)\n *(?:case|public static (?:let|var)) `?(\w+)", body):
                constants.setdefault((name, case), set()).update(re.findall(r"\w+", listed))
            for number, case in re.findall(r"case (-?\d+): self = \.(\w+)", body):
                constants.setdefault((name, case), set()).add(str(float(number)))
        checked = 0
        for function in self.functions:
            call = self.cpp[function.c_name]
            declared = {self.swift_key(call, p.name): p for p in call.parameters or []}
            for name, type_, default in function.parameters:
                parameter = declared.get(key(name))
                if not parameter:
                    continue
                with self.subTest(function.c_name, parameter=name):
                    header, given = words(parameter.default), words(default)
                    if default in ("", "nil"):
                        continue
                    self.assertTrue(header, f"{default} is not in the headers")
                    checked += 1
                    numbers = [w for w in header if re.match(r"\.?\d", w)]
                    enum = type_.rpartition(".")[2]
                    cases = re.findall(r"\. (\w+)", default)
                    if default == "[ ]":
                        self.assertIn(numbers, [[], [str(0.0)]])
                    elif cases and (enum, cases[0]) in constants:
                        names = [w for w in header if re.match(r"[A-Z]\w*_\w+|\d", w)]
                        found = [constants[enum, c] for c in cases]
                        self.assertTrue(all(any(n in f for f in found) for n in names), f"{default} for {header}")
                    elif default in ("true", "false"):
                        self.assertIn(header, [[default], [str(float(default == "true"))]])
                    elif [w for w in given if re.match(r"\.?\d", w)] != numbers:
                        self.fail(f"{default} for {header}")
        self.assertGreater(checked, 500)

    def test_every_argument_reaches_opencv(self):
        for call in self.calls:
            used = {w for a in call.arguments for w in re.findall(r"\w+", " ".join(a))}
            for _, name in call.prototype:
                if name.startswith("arg_"):
                    with self.subTest(call.name, argument=name):
                        self.assertTrue({name, "value_" + name[4:]} & used)

    def test_both_forms_of_a_function_have_the_same_parameters(self):
        """The form that returns a result calls the one that fills it, so a wrong default here hides a right one there."""
        functions = {}
        for declared in re.finditer(r"\n( *)(?:[a-z@]+ )*func (`?\w+`?)\(", self.swift):
            opening = declared.end() - 1
            depth = 0
            for close in range(opening, len(self.swift)):
                depth += (self.swift[close] == "(") - (self.swift[close] == ")")
                if not depth:
                    break
            line = self.swift[close:self.swift.index("\n", close)]
            end = self.swift.index(f"\n{declared.group(1)}}}\n", close) if line.endswith("{") else close
            functions.setdefault(declared.group(2), []).append(
                (parameters(self.swift[opening + 1:close]), self.swift[close:end]))
        checked = 0
        for name, forms in functions.items():
            for given, body in forms:
                if re.search(rf"try [Ss]elf\.{re.escape(name)}\(.*into:", body):
                    with self.subTest(name, parameters=given):
                        self.assertTrue(any(len(p) > len(given) and p[:len(given)] == given for p, _ in forms))
                        checked += 1
        self.assertGreater(checked, 400)

    def test_defaults_computed_in_cpp_are_those_of_the_headers(self):
        checked = 0
        for call in self.calls:
            for parameter, argument in zip(call.parameters or [], call.arguments):
                local = re.search(rf"auto value_{parameter.name} = (.*);", call.body)
                fallback = re.search(r" \? .* : (.*)", " ".join(plain.tokens(local.group(1)) if local else argument))
                if fallback and parameter.default and "noArray" not in parameter.default:
                    with self.subTest(call.name, parameter=parameter.name):
                        expected = words(self.expected_default(call, parameter))
                        given = words(fallback.group(1))
                        self.assertIn(" ".join(expected), " ".join(given))
                        checked += 1
        self.assertGreater(checked, 30)

    def test_struct_fields_are_copied_to_their_namesakes(self):
        sources = "\n".join(p.read_text() for p in sorted((ROOT / "Sources/CLegoCV/Generated").glob("*.hpp")))
        bridges = re.findall(r"template <> struct Bridge<([\w:]+)> \{(.*?)\n\};", sources, re.S)
        self.assertGreater(len(bridges), 40)
        for name, body in bridges:
            with self.subTest(name):
                reading, _, writing = body.partition("static C out(")
                for part in (reading, writing):
                    copied = re.findall(r"result\.(\w+) = .*?value\.(\w+)(?! ?\[)\b", part)
                    self.assertEqual([key(a) for a, _ in copied], [key(b) for _, b in copied])
                fields = {f for f, type_ in self.headers.fields.get(name, {}).items() if any("CV_PROP" in w for w in type_)}
                self.assertLessEqual({key(f) for f in fields}, {key(w) for w in re.findall(r"value\.(\w+)", reading)})
        for left, right in re.findall(r"\n +value\.(\w+) = (?:try )?(?:unsafe )?(?:\w+\.lower\()?(?:optional: )?(?:self\.)?`?(\w+)", self.swift) + \
                re.findall(r"\n +self\.(\w+) = .*?\bvalue\.(\w+)", self.swift):
            with self.subTest(left):
                self.assertEqual(key(left), key(right))

    def test_kept_matrices_are_copied_as_decided(self):
        keeping = {"borrow": ".no", "retain": ".reading", "clone": ".writing"}
        functions = {}
        for function in self.functions:
            functions.setdefault(function.c_name, []).append(function.body)
        checked = 0
        for overrides in self.overrides:
            for signature, choices in overrides.get("mat_inputs", {}).items():
                target, _, listed = signature[:-1].rpartition("(")  # operator () also has parentheses
                declared = [p.rpartition(" ")[::2] for p in listed.split(", ") if p]
                target, types = target.replace(".", "::"), {name: type_ for type_, name in declared}
                matching = [c for c in self.calls if (c.target == target or f"{c.target}::{c.target.rpartition('::')[2]}" == target)
                            and [key(p.name) for p in c.parameters or []] == [key(n) for _, n in declared]]
                if target == "cv::detail::SphericalProjector::SphericalProjector":
                    # The Swift initializer combines three operations. Check each against the headers.
                    factory = self.cpp["lcv_stitching_detail_SphericalProjector_new"]
                    base = "cv::detail::ProjectorBase"
                    self.assertIn("scale", self.headers.fields[base])
                    camera, = self.headers.overloads(base + "::setCameraParams")
                    self.assertEqual([p.name for p in camera[:2]], ["K", "R"])
                    self.assertTrue(camera[2].default)
                    self.assertIn("cv::makePtr<cv::detail::SphericalProjector>()", factory.body)
                    self.assertIn("projector->scale = arg_scale;", factory.body)
                    self.assertIn("projector->setCameraParams(lcv::mat(arg_K), lcv::mat(arg_R));", factory.body)
                    matching = [factory]
                with self.subTest(signature):
                    self.assertTrue(matching)
                for call, (name, choice) in ((c, item) for c in matching for item in choices.items()):
                    bodies = "".join(functions[call.name])
                    prototype = {key(n.removeprefix("arg_")): t for t, n in call.prototype}
                    if types[name] == "Mat" and "lcv_mat" not in prototype[key(name)]:
                        continue          # the same names in an overload for numbers
                    with self.subTest(signature, argument=name):
                        checked += 1
                        mutable = re.findall(r"\.withMutableHandle\w* \{ _arg_(\w+)|&_arg_(\w+)", bodies)
                        kept = re.findall(r'\.withArgumentHandles?\("[^"]*", keeping: (\.\w+)\) \{ _arg_(\w+?)(?:_items)?\b', bodies)
                        swift_name = self.swift_key(call, name)
                        if types[name] == "vector_UMat":
                            self.assertRegex(call.body, rf"lcv::in<std::vector<cv::UMat>>\(\*?arg_{name}\)")
                        if types[name] == "UMat":
                            self.assertIn(f"lcv::Bridge<cv::UMat>::in(arg_{name})", call.body)
                        if choice == "inout":
                            self.assertIn(swift_name, {key(n) for pair in mutable for n in pair})
                        elif types[name] in ("Mat", "vector_Mat", "UMat", "vector_UMat"):
                            # The C++ bridge always copies UMat, so Swift can lend the original pixels.
                            access = ".no" if "UMat" in types[name] else keeping[choice]
                            self.assertEqual({k for k, n in kept if key(n) == swift_name}, {access})
                        elif choice == "clone":
                            simple = types[name].rpartition("_")[2]
                            fields = next(f for c, f in self.headers.fields.items() if c.endswith("::" + simple) and f)
                            matrices = [f for f, type_ in fields.items() if "Mat" in type_]
                            self.assertTrue(matrices)
                            for field in matrices:
                                self.assertRegex(call.body, rf"(\w+\.{field}) = \1\.clone\(\);")
        self.assertGreater(checked, 200)


if __name__ == "__main__":
    unittest.main()
