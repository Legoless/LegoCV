"""Swift declarations. One model drives both this file and cpp.py."""

import re
import textwrap
from collections import defaultdict

from . import defaults, docs
from .naming import escaped, label
from .types import ClassInfo, ValueInfo


def nested(path, declaration):
    outer, _, _ = path.rpartition(".")
    if not outer:
        return declaration
    return f"extension {outer} {{\n" + textwrap.indent(declaration, "  ") + "}\n"


def _comment(doc, cpp):
    lines = docs.text(doc)
    return docs.comment(lines + ([""] if lines else []) + [f"C++: `{cpp}`"], 0)


def namespaces(model):
    filled = {"CV"} | {info.swift for table in (model.enums, model.classes, model.values)
                       for info in table.values()}
    names = set()
    for path in filled | {
        model.swift_path(c.source.name.rsplit(".", 1)[0]) for calls in model.calls.values()
        for c in calls if not c.owner
    }:
        if path not in filled:
            names.add(path)
        while "." in path:
            path = path.rsplit(".", 1)[0]
            if path not in filled:
                names.add(path)
    return "\n".join(nested(p, _access(model, "cv" + p[2:], f"public enum {p.split('.')[-1]} {{}}\n"))
                     for p in sorted(names))


def enum(info):
    simple = info.swift.split(".")[-1]
    result = _comment(info.source.doc, info.cpp)
    if info.source.named_here:
        group = info.cpp.rsplit("::", 1)[0]
        result = docs.comment([f"OpenCV constants in `{group}`."], 0)
    kind = "struct" if info.options else "enum"
    attribute = "" if info.options else "@nonexhaustive "       # a later release can add constants
    protocol = "OpenCVOptions" if info.options else "OpenCVEnum"
    lines = [f"{attribute}public {kind} {simple}: {protocol}, Bridged {{"]
    if info.options:
        lines += ["  public let rawValue: Int", "  public init(rawValue: Int) { self.rawValue = rawValue }", ""]
    seen = {}
    for case, number, constants in info.cases:
        line = next((docs.brief(c.doc) for c in constants if c.doc), [])
        line += [", ".join(f"`{c.name}`" for c in constants)]
        lines.append(docs.comment(line, 2).rstrip())
        if info.options:
            value = f"Self(rawValue: {number})" if number else "[]"
            lines.append(f"  public static let {escaped(case)}: Self = {value}")
        elif number in seen:
            lines.append(f"  public static var {escaped(case)}: Self {{ .{seen[number]} }}")
        else:
            lines.append(f"  case {escaped(case)}")
            seen[number] = case
    if not info.options:
        lines += ["  /// A raw value not named by these headers.", "  case other(Int)", "",
                  "  public init(rawValue: Int) {", "    switch rawValue {"]
        lines += [f"    case {n}: self = .{c}" for n, c in seen.items()]
        lines += ["    default: self = .other(rawValue)", "    }", "  }", "",
                  "  public var rawValue: Int {", "    switch self {"]
        lines += [f"    case .{c}: {n}" for n, c in seen.items()]
        lines += ["    case .other(let value): value", "    }", "  }"]
    return nested(info.swift, result + "\n".join(lines + ["}", ""]))


def _default(info, f):
    if info.source:
        member = next((p for p in info.source.properties if "." + p.name == f.access), None)
        if member and member.default:
            result = defaults.translate(member.default, f.type)
            if result is None:
                raise SystemExit(f"error: cannot translate {member.default}, the default of {info.name}{f.access}")
            return result
        reviewed = member and member.default is None     # null in field_defaults: an argument without a default
        if reviewed or any(c.constructor and c.item is not None for c in info.functions) or f.type.kind != "number":
            return None
        raise SystemExit(f"error: the headers give no default for {info.name}{f.access}. Read the constructor and add it "
                         f"to field_defaults in overrides/{info.module}.json")
    if f.type.kind == "number":
        return "false" if f.type.swift == "Bool" else "0"
    if f.type.kind == "enum" and f.type.of.options:
        return "[]"
    return None


def _memberwise(info):
    lines, args = [], []
    vector = info.style in ("vector", "matrix")
    for f in info.fields:
        arg = ("_ " if vector else "") + escaped(f.name) + ": " + f.type.swift
        default = _default(info, f)
        args.append(arg + (" = " + default if default is not None else ""))
    lines.append("  public init(" + ", ".join(args) + ") {")
    for f in info.fields:
        lines.append(f"    self.{f.name} = {escaped(f.name)}")
    lines += ["  }"]
    if info.style == "vector":
        args = ", ".join("value" for _ in info.fields)
        lines += ["", f"  public static func all(_ value: {info.fields[0].type.swift}) -> Self {{ Self({args}) }}"]
    if info.name == "cv.Range":
        lines += ["", "  public static var all: Self { Self(start: Int(Int32.min), end: Int(Int32.max)) }"]
    return lines


def _unsafe(t):
    return t.kind == "mat" or not t.plain and not (t.kind == "value" and t.of.style == "handwritten")


def _zero(t):
    return ("unsafe " if _unsafe(t) and t.kind != "mat" else "") + t.zero


def _lower_field(f):
    value = escaped(f.name)
    if f.type.kind == "mat":
        return f"unsafe {value}.lower(&arena)"
    return ("try " if f.type.throws else "") + ("unsafe " if _unsafe(f.type) else "") + f.type.lower(value)


def value(info):
    simple = info.swift.rsplit(".", 1)[-1]
    conformances = "Sendable" if any(f.type.is_mat or f.type.is_mat_list for f in info.fields) else "Sendable, Hashable"
    lines = [f"public struct {simple}: {conformances} {{"]
    for field in info.fields:
        lines += docs.comment(docs.text(field.doc), 2).splitlines()
        lines.append(f"  public var {escaped(field.name)}: {field.type.swift}")
    constructors = [c for c in info.functions if c.constructor]
    for c in constructors:
        lines += ["", textwrap.indent(functions(c).rstrip(), "  ")]
    if not any(c.item is not None for c in constructors):
        lines += [""] + _memberwise(info)
    lines += ["}", ""]
    result = nested(info.swift, _comment(info.doc, info.cpp) + "\n".join(lines))
    unsafe = "" if info.plain else "@unsafe "
    lines = [f"extension {info.swift}: {unsafe}Bridged {{"]
    if info.plain:
        lines += [f"  func lower(_ arena: inout Arena) throws(OpenCVError) -> {info.c} {{ try c }}", "",
                  f"  var c: {info.c} {{", "    get throws(OpenCVError) {"]
        pad = "      "
    else:
        lines += [f"  func lower(_ arena: inout Arena) throws(OpenCVError) -> {info.c} {{"]
        pad = "    "
    lines += [f"{pad}var value = {_zero(info.type())}"]
    for field in info.fields:
        lines.append(pad + ("" if info.plain else "unsafe ") + f"value.{field.name} = {_lower_field(field)}")
    lines.append(pad + ("return value" if info.plain else "return unsafe value"))
    if info.plain:
        lines.append("    }")
    lines += ["  }", ""]
    effect = "" if info.plain else " throws(OpenCVError)"
    attempt = "" if info.plain else "try "
    attempt += "" if info.plain else "unsafe "
    lines += [f"  static func lift(_ value: {info.c}){effect} -> Self {{ {attempt}Self(lifting: value) }}", "",
              f"  private init(lifting value: {info.c}){effect} {{"]
    for f in info.fields:
        expr = _lift(f.type, "value." + f.name)
        if not info.plain and not _unsafe(f.type):
            expr = "unsafe " + expr
        lines.append(f"    self.{f.name} = {expr}")
    lines += ["  }"]
    return result + "\n" + "\n".join(lines + ["}", ""])


def _bases(info):
    while info.base:
        info = info.base
        yield info


def _inherits_constructors(info):
    """Whether Swift would offer a base class's initializers here, which make a C++ object of the base class."""
    return any(c.constructor for base in _bases(info) for c in base.functions)


def _class(info, functions, subclasses):
    simple = info.swift.rsplit(".", 1)[-1]
    base = info.base.swift if info.base else "@unsafe Bridged"
    final = "" if info.derived else "final "
    lines = [f"@safe public {final}class {simple}: {base} {{"]
    if not info.base:
        required = "required " if info.derived else ""
        lines += ["  let handle: OpaquePointer",
                  "  " + required + "init(adopting handle: OpaquePointer) { unsafe self.handle = handle }"]
        if any(_inherits_constructors(c) for c in subclasses):
            lines += ["  // A subclass that implements only the initializer above does not inherit the public ones. Those",
                      "  // would make a C++ object of this class.",
                      "  init(notInherited handle: OpaquePointer) { unsafe self.handle = handle }"]
        lines += [f"  deinit {{ unsafe {info.handle}_free(handle) }}", "",
                  "  func lower(_ arena: inout Arena) -> OpaquePointer? {",
                  "    arena.keep(self)", "    return unsafe handle", "  }",
                  "  static func lift(_ value: OpaquePointer?) -> Self { unsafe Self(adopting: value!) }"]
    elif _inherits_constructors(info):
        lines += ["  required init(adopting handle: OpaquePointer) { unsafe super.init(adopting: handle) }"]
    for method in functions:
        lines += ["", textwrap.indent(method.rstrip(), "  ")]
    return nested(info.swift, _comment(info.source.doc, info.cpp) + "\n".join(lines + ["}", ""]))


def _items(call, into):
    outputs = []
    if call.result and not (call.fluent or (into and call.result.is_mat)):
        outputs.append(("result", call.result))
    outputs += [(p.swift, p.type) for p in call.outputs if not into or not p.type.is_mat]
    return outputs


def _tuple(items):
    if len(items) == 1:
        return items[0][1]
    return "(" + ", ".join(f"{label(name)}: {value}" for name, value in items) + ")"


def _inputs(call, omit):
    return [p for p in call.inputs if not (omit and p.mode == "IO" and p.nullable)]


def _arguments(call, inputs, into, forward=False):
    args = []
    for p in inputs:
        name = escaped(p.swift)
        if forward:
            args.append(("" if p.label == "_" else label(p.label) + ": ") +
                        ("&" if p.mode == "IO" else "") + name)
        else:
            args.append(("_ " if p.label == "_" else "") + name + ": " +
                        ("inout " if p.mode == "IO" else "") + p.swift_type +
                        (" = " + p.default if p.default is not None else ""))
    if into:
        for i, p in enumerate(call.mats):
            key = "into" if i == 0 else label(p.swift)
            args.append(f"{key}: &_out_{p.swift}" if forward else
                        ("into " if i == 0 else "") + escaped(p.swift) + ": inout Mat")
    return args


def _method(call, inputs, into):
    access = "" if call.internal else "public "
    if call.constructor:
        name = ("convenience " if isinstance(call.owner, ClassInfo) else "") + "init"
    else:
        if call.override:
            access += "override "
        if call.static:
            access += "class " if call.override or call.overridden else "static "
        elif call.mutating:
            access += "mutating "
        name = "func " + escaped(call.name)
    args = _arguments(call, inputs, into)
    result = [(n, t.swift) for n, t in _items(call, into)]
    suffix = " throws(OpenCVError)"
    if result or call.fluent:
        suffix += " -> " + ("Self" if call.fluent else _tuple(result))
    decl = access + name
    body = ", ".join(args)
    if len(decl) + len(body) + len(suffix) > 112 and args:
        body = "\n  " + ",\n  ".join(args) + "\n"
    return decl + "(" + body + ")" + suffix


def _forward(call, inputs):
    """Make fresh matrices and call the overload accepting inout destinations."""
    body = [f"var _out_{p.swift} = Mat()" for p in call.mats]
    other = _items(call, True)
    args = _arguments(call, inputs, True, forward=True)
    prefix = "let _other = " if other else ""
    target = ("Self." if call.static else "self.") + call.name
    body.append(f"{prefix}try {target}({', '.join(args)})")
    result = []
    for name, t in _items(call, False):
        item = "_out_" + name if t.is_mat else "_other" + (("." + name) if len(other) > 1 else "")
        result.append((name, item))
    return body + ["return " + _tuple(result)]


def _lower(t, value):
    if t.kind in ("mat", "pointer", "object"):
        return f"unsafe {value}.lower(&_arena)"
    return ("try " if t.throws else "") + ("unsafe " if _unsafe(t) else "") + t.lower(value).replace("arena.", "_arena.")


def _lift(t, value):
    if t.kind == "pointer" and t.swift.endswith("?"):
        return f"unsafe {value}.map {{ unsafe {t.of.swift}.lift($0) }}"
    if t.is_mat_list:
        return f"try unsafe Mat.liftArray({value})"
    if t.kind in ("object", "pointer"):
        return f"unsafe {t.swift}.lift({value})"
    expr, throws = t.lift(value)
    return ("try " if throws else "") + ("unsafe " if _unsafe(t) else "") + expr


def _borrow(call, p):
    method = "withHandle" + ("s" if p.type.is_mat_list else "")
    if p.ownership:
        keeping = {"borrow": "no", "retain": "reading", "clone": "writing"}[p.ownership]
        # Bridge<UMat>::in copies every input, including those OpenCV keeps or edits.
        if (p.type.element if p.type.is_mat_list else p.type).cpp == "cv::UMat":
            keeping = "no"
        method = method.replace("with", "withArgument")
        method += f'("{call.source.name.removeprefix("cv.")}", keeping: .{keeping})'
    return escaped(p.swift) + "." + method


def _body(call, inputs):
    before, args, after, borrowed, mutable = [], [], [], [], []
    if call.owner and not (call.static or call.constructor):
        owner = call.owner.type()
        before.append(("var" if call.mutating else "let") + " _instance = " + _lower(owner, "self"))
        args.append("&_instance" if call.mutating else "_instance")
        if call.mutating:
            after.append("self = " + _lift(owner, "_instance"))
    for p in call.params:
        if p.fixed is not None:
            continue
        name, t = escaped(p.swift), p.type
        arg = "_arg_" + p.swift
        if p.mode == "IO" and p not in inputs:
            args.append("nil")
            continue
        if p.mode == "I" and (t.is_mat or t.is_mat_list):
            borrowed.append((_borrow(call, p), arg, t.is_mat_list))
            args.append(arg)
            continue
        if t.is_mat:
            args.append(arg)
            if p.mode == "IO":
                mutable.append((name + ".withMutableHandle", arg, False))
            continue
        if p.mode == "O":
            before.append(f"var {arg} = {_zero(t)}")
            args.append("&" + arg)
            continue
        if t.kind in ("mat", "pointer", "object") and (p.nullable or p.fallback is not None):
            expr = f"unsafe {name}?.lower(&_arena)"
        elif p.fallback is not None:
            expr = f"try unsafe _arena.lower(optional: {name})"
        else:
            expr = _lower(t, name)
        if p.mode == "IO":
            before.append(f"var {arg} = {expr}")
            args.append("&" + arg)
            if t.kind == "floatref":
                after.append(f"{name} = {arg}")
            else:
                after.append(f"{name} = " + _lift(t, arg))
        elif expr == name:
            args.append(expr)
        else:
            before.append(f"let {arg} = {expr}")
            args.append(arg)
    result = call.owner.type() if call.constructor else call.result
    if result and not call.fluent:
        if result.is_mat:
            args.append("_result")
        else:
            before.append(f"var _result = {_zero(result)}")
            args.append("&_result")
    if any("_arena" in line for line in before):
        before = ["var _arena = Arena()", "defer { _arena.end() }"] + before
    for p in call.mats:
        arg = "_result" if p.name == "result" and result and result.is_mat else "_arg_" + p.swift
        handle = {"updates": ".withUpdatedHandle", "zeroed": ".withZeroedHandle"}.get(p.unwritten, ".withOutputHandle")
        mutable.append((escaped(p.swift) + handle, arg, False))
    operation = f"{call.c}({', '.join(args)})"
    scopes = borrowed + mutable
    unsafe = "unsafe " if scopes or any(a.startswith(("&", "nil")) for a in args) or any(
        "unsafe " in line for line in before) else ""
    operation = f"try {unsafe}check({operation})"
    if call.constructor:
        after.append("unsafe self.init(adopting: _result!)" if isinstance(call.owner, ClassInfo)
                     else "self = " + _lift(result, "_result"))
    elif call.fluent:
        after.append("return self")
    else:
        returns = [("result", _lift(result, "_result"))] if result and not result.is_mat else []
        returns += [(p.swift, _lift(p.type, "_arg_" + p.swift)) for p in call.outputs if not p.type.is_mat]
        if returns:
            after.append("return " + _tuple(returns))
    # Adopt owned results before a mutable handle's final exclusivity check can throw.
    # Initializers must initialize self outside of the closure.
    tail = after if call.constructor or call.mutating else []
    body = [operation] + ([] if tail else after)
    prefix = "return " if body[-1].startswith("return ") else ""
    for method, arg, array in reversed(scopes):
        if arg == "_arg_dst" and call.source.name in ("cv.threshold", "cv.thresholdWithMask"):
            method += "(dryRun: type.contains(.dryrun))"
        parameters = arg
        if array:
            parameters = f"{arg}_items, {arg}_count"
            body.insert(0, f"let {arg} = unsafe lcv_array(data: UnsafeMutableRawPointer(mutating: {arg}_items), "
                           f"count: {arg}_count)")
        body = [f"{prefix}try {method} {{ {parameters} throws(OpenCVError) in"] + [
            "  " + line for line in body] + ["}"]
    return before + body + tail


def _unwritten(call, returned=False):
    """What the caller gets where OpenCV does not write, for example outside a mask."""
    if call.source.name == "cv.thresholdWithMask":
        return ["Pixels outside the mask keep their values. With `.dryrun`, `dst` stays unchanged."]
    if call.empty_on_failure:
        outputs = " and ".join(f"`{p.swift}`" for p in call.empty_on_failure)
        return [f"When the result is `false`, {outputs} are empty."]
    updated = " and ".join(f"`{p.swift}`" for p in call.mats if p.unwritten == "updates")
    if not updated:
        return []
    if call.source.name == "cv.threshold":
        return ["With `.dryrun`, the returned `dst` is empty." if returned else "With `.dryrun`, `dst` stays unchanged."]
    if returned:
        return [f"Elements of {updated} that OpenCV does not write, for example outside a mask, are 0."]
    return [f"Elements of {updated} that OpenCV does not write, for example outside a mask, keep their content, "
            "or are 0 if the shape or type does not fit."]


def _description(call):
    if call.name == "getNode" and call.source.name in ("cv.FileStorage.operator[]", "cv.FileNode.operator[]"):
        return "Looks up a key. A missing key returns an empty node. Check `empty()` before reading its value."
    return {
        "cv.FileStorage.root": "Returns the top-level mapping. Throws `OpenCVError` if the stream does not exist.\n"
                               "@param streamidx Zero-based stream index. A YAML document can contain several streams.",
        "cv.FileNode.name": "Returns the key or an empty string for a nameless or missing node.",
        "cv.FileNode.real": "Reads an integer or real value as a `Double`. Throws `OpenCVError` for any other node.",
        "cv.FileNode.string": "Reads a text value. Throws `OpenCVError` for any other node.",
    }.get(call.source.name, call.source.doc)


def functions(call):
    methods = []
    doc = _description(call)
    optional = any(p.mode == "IO" and p.nullable for p in call.inputs)
    cpp = call.source.name.replace(".", "::")
    names = {p.name: a.name for p, a in zip(call.params, call.source.arguments)}
    for omit in ([True, False] if optional else [False]):
        inputs = _inputs(call, omit)
        for into in ([False, True] if call.mats else [False]):
            provided = [(names[p.name], p.swift) for p in inputs]
            if into:
                provided += [(names.get(p.name, p.swift), p.swift) for p in call.mats]
            outputs = [(names[p.name], p.swift) for p in call.outputs if not (into and p.type.is_mat)]
            label_ = "result" if call.result and not (into and call.result.is_mat) else None
            if into or call.variant:
                comment = docs.brief(doc)
                if call.initial_guess:
                    initial = ", ".join(f"`{p.swift}`" for p in inputs if p.mode == "IO")
                    comment.append(f"Uses {initial} as the initial estimate and replaces them with the solution.")
                if into:
                    if not call.empty_on_failure:
                        comment += ["Reuses the destination's pixels when they are exclusive and the shape and type fit."]
                    comment += _unwritten(call)
                comment.append(f"C++: `{cpp}`")
            else:
                comment = docs.function(doc, provided, outputs, label_, cpp,
                                        _unwritten(call, returned=True))
            if call.requires_filesystem:
                comment += ["", "- Throws: `OpenCVError` with `stsNotImplemented` when OpenCV has no filesystem support."]
            lines = [docs.comment(comment, 0).rstrip()]
            if call.fluent:
                lines.append("@discardableResult")
            if docs.is_deprecated(call.source.doc):
                lines.append("@available(*, deprecated)")
            lines.append(_method(call, inputs, into) + " {")
            body = _forward(call, inputs) if call.mats and not into else _body(call, inputs)
            lines += ["  " + line for line in body] + ["}", ""]
            methods.append("\n".join(lines))
    return "\n".join(methods)


def _chunks(prefix, parts, limit=900):
    chunks, chunk, size = [], [], 0
    for part in parts:
        lines = part.count("\n")
        if chunk and size + lines > limit:
            chunks.append(chunk)
            chunk, size = [], 0
        chunk.append(part)
        size += lines
    if chunk:
        chunks.append(chunk)
    for i, chunk in enumerate(chunks):
        suffix = str(i+1) if len(chunks) > 1 else ""
        yield f"{prefix}{suffix}.swift", "internal import CLegoCV\n\n" + "\n".join(chunk)


def _access(model, name, declaration):
    """Declarations that only LegoCV's tests use are internal."""
    if not model.overrides.listed("internal", name):
        return declaration
    return re.sub(r"^( *(?:@\w+ )*)public ", r"\1", declaration, flags=re.M)


def files(model):
    yield "Namespaces.swift", namespaces(model)
    for module, calls in model.calls.items():
        name = module[:1].upper() + module[1:]
        enums = [enum(e) for e in model.enums.values() if e.module == module]
        yield from _chunks(name + "Enums", enums)
        values = [_access(model, v.name, value(v)) for v in model.values.values() if v.module == module and v.style != "handwritten"]
        yield from _chunks(name + "Values", values)
        classes = []
        for cls in model.classes.values():
            if cls.source.module == module:
                subclasses = [c for c in model.classes.values() if cls in _bases(c)]
                declared = _class(cls, [functions(c) for c in cls.functions], subclasses)
                classes.append(_access(model, cls.source.name, declared))
        yield from _chunks(name + "Classes", classes)
        free = defaultdict(list)
        for call in calls:
            if isinstance(call.owner, ValueInfo) and call.constructor:
                continue
            if not isinstance(call.owner, ClassInfo):
                scope = call.owner.swift if call.owner else model.swift_path(call.source.name.rsplit(".", 1)[0])
                free[scope].append(functions(call))
        extensions = []
        for scope, methods in free.items():
            for method in methods:
                extensions.append(f"extension {scope} {{\n" + textwrap.indent(method, "  ") + "}\n")
        yield from _chunks(name + "Functions", extensions)
