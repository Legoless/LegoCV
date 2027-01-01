"""Instrument matrix handles in a disposable copy of the C++ bindings."""

from .types import ValueInfo


def inventory(api):
    """Public calls which actually receive a diagnostic prologue."""
    for calls in api.calls.values():
        for call in calls:
            if not call.internal and instrument(call, []):
                yield call.c


def visit(t, expression, name, operation, level=0):
    """Walk the C representation before lowering inputs or after publishing outputs."""
    if t.is_mat:
        yield f'audit.{operation}("{name}", {expression});'
    elif t.kind == "list":
        item = f"element{level}"
        direction = "true" if operation == "input" else "false"
        yield f'audit.each<{t.element.c}>({expression}, {direction}, [&](auto &{item}) {{'
        for line in visit(t.element, item, name, operation, level + 1):
            yield "  " + line
        yield "});"
    elif t.kind == "value":
        for field in t.of.fields:
            if field.type.contains_mat:
                yield from visit(field.type, expression + "." + field.name, name + "." + field.name, operation)


def instrument(call, body):
    before, after = [], []
    for p in call.params:
        if p.fixed is not None or not p.type.contains_mat:
            continue
        t, arg = p.type, "arg_" + p.name
        if p.mode == "I":
            if p.ownership == "clone" and t.cpp in ("cv::Mat", "std::vector<cv::Mat>"):
                # Swift already made a packed, private copy for OpenCV to modify.
                continue
            if p.fallback is not None:
                before.append(f"auto saved_{p.name} = {arg} ? *{arg} : {t.c}{{}};")
                before.append(f"if ({arg}) {arg} = &saved_{p.name};")
                arg = "saved_" + p.name
            before.extend(visit(t, arg, p.name, "input"))
        else:
            expr = arg if t.is_mat else f"(*{arg})"
            lines = list(visit(t, expr, p.name, "output"))
            if p.nullable and not t.is_mat:
                lines = [f"if ({arg}) {{"] + ["  " + line for line in lines] + ["}"]
            after.extend(lines)
    if isinstance(call.owner, ValueInfo) and not call.constructor and not call.static:
        t = call.owner.type()
        if t.contains_mat:
            if call.mutating:
                after.extend(visit(t, "(*instance)", "self", "output"))
            else:
                before.extend(visit(t, "instance", "self", "input"))
    result = call.owner.type() if call.constructor else call.result
    if result and result.contains_mat:
        after.extend(visit(result, "result" if result.is_mat else "(*result)", "result", "output"))
    if not before and not after:
        return body
    start = [f'lcv::InputChecks audit("{call.c}");']
    return start + before + body + after
