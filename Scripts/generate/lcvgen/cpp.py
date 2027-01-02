"""Emit the private C API and the C++ that calls OpenCV."""

from string import Template

from .types import ClassInfo, ValueInfo


def ordered_values(model):
    """C needs a full definition of every field before the enclosing struct."""
    seen, order = set(), []

    def visit(value):
        if value.name in seen or value.style == "handwritten":
            return
        seen.add(value.name)
        for field in value.fields:
            if field.type.kind == "value":
                visit(field.type.of)
        order.append(value)

    for value in model.values.values():
        visit(value)
    return order


def _declaration(type_, name):
    return type_ + ("" if type_.endswith("*") else " ") + name


def _signature(call):
    args = []
    if call.owner and not (call.static or call.constructor):
        if isinstance(call.owner, ClassInfo):
            args.append(f"{call.owner.handle} *instance")
        else:
            args.append(_declaration(call.owner.c, ("*" if call.mutating else "") + "instance"))
    for p in call.params:
        if p.fixed is not None:
            continue
        t = p.type
        c = t.c
        if p.mode != "I" and not t.is_mat:
            c += " *"
        elif p.fallback is not None and t.kind not in ("pointer", "object"):
            c = "const " + c + " *"
        elif t.is_mat and p.mode == "I":
            c = "const " + c
        args.append(_declaration(c, "arg_" + p.name))
    result = call.owner.type() if call.constructor else call.result
    if result and not call.fluent:
        args.append(_declaration(result.c, "result" if result.is_mat else "*result"))
    return f"lcv_status {call.c}({', '.join(args) or 'void'})"


def header(model):
    lines = ['#ifndef LCV_GENERATED_H', '#define LCV_GENERATED_H', '', '#include "lcv_runtime.h"',
             '', '#ifdef __cplusplus', 'extern "C" {', '#endif', '']
    for cls in model.classes.values():
        if not cls.base:
            lines += [f"typedef struct {cls.handle} {cls.handle};",
                      f"void {cls.handle}_free({cls.handle} *instance) LCV_NOEXCEPT;"]
    for value in ordered_values(model):
        lines += ["", f"typedef struct {value.c} {{"]
        lines += ["  " + _declaration(f.type.c, f.name) + ";" for f in value.fields]
        lines += [f"}} {value.c};"]
    for module, calls in model.calls.items():
        lines += ["", f"// MARK: {module}", ""]
        lines.extend(_signature(call) + " LCV_NOEXCEPT;" for call in calls)
    return "\n".join(lines + ["", "#ifdef __cplusplus", "}", "#endif", "#endif", ""])


def _input(t, v):
    if t.kind == "depth":
        return f"lcv::depth({v})"
    if t.kind == "mattype":
        return f"lcv::type({v})"
    if t.kind == "list" and t.element.kind == "mattype":
        return f"lcv::types({v})"
    if t.kind == "object":
        return f"lcv::ref<{t.cpp}>({v})"
    if t.kind == "pointer":
        return f"lcv::ptr<{t.of.cpp}>({v})"
    if t.kind == "list" and t.element.kind == "object":
        return f"lcv::objectCopies<{t.element.cpp}>({v})"
    if t.cpp == "cv::Mat":
        return f"lcv::mat({v})"
    if t.cpp == "cv::UMat":
        return f"lcv::Bridge<cv::UMat>::in({v})"
    if t.kind == "number" and t.cpp != "char" or t.as_int:
        return v
    return f"lcv::in<{t.cpp}>({v})"


def _output(t, v, *, field=False):
    if t.kind == "pointer" and t.swift.endswith("?"):
        return f"{v} ? lcv::out<{t.cpp}>(results, {v}) : nullptr"
    if t.kind == "depth":
        return f"lcv::depthToC({v})"
    if t.kind == "object":
        return f"results.keep(lcv::newObject(cv::makePtr<{t.cpp}>(std::move({v}))))"
    if t.kind == "number" and t.cpp != "char" or t.as_int:
        return v
    if not field and t.contains_mat:
        return f"lcv::take(results, std::move({v}))"
    return f"lcv::out<{t.cpp}>(results, {v})"


def _value_bridge(info):
    lines = [f"template <> struct Bridge<{info.cpp}> {{", f"  using C = {info.c};",
             f"  static {info.cpp} in(const C &value) {{", f"    {info.cpp} result{{}};"]
    for f in info.fields:
        lines.append(f"    result{f.access} = {_input(f.type, 'value.' + f.name)};")
    lines += ["    return result;", "  }", f"  static C out(Results &results, const {info.cpp} &value) {{",
              "    C result{};"]
    for f in info.fields:
        lines.append(f"    result.{f.name} = {_output(f.type, 'value' + f.access, field=True)};")
    if not any("(results," in line for line in lines):
        lines = [line.replace("Results &results,", "Results &,") for line in lines]
    return "\n".join(lines + ["    return result;", "  }", "};", ""])


def _includes(model, module):
    """Use only the headers that actually supply declarations to this module."""
    headers = [c.source.header for c in model.calls[module]]
    if any(c.requires_filesystem for c in model.calls[module]):
        headers.append("opencv2/core/utils/filesystem.hpp")
    headers += [c.source.header for c in model.classes.values() if c.source.module == module]
    headers += [v.header for v in model.values.values() if v.module == module]
    headers += [e.source.header for e in model.enums.values() if e.module == module]
    return sorted(set(headers) - {"opencv2/core.hpp"})


def bridge(model, module):
    guard = f"LCV_{module.upper()}_HPP"
    lines = [f"#ifndef {guard}", f"#define {guard}", "", '#include "lcv_runtime.hpp"',
             '#include "../include/Generated/lcv_generated.h"']
    # A module can call a method inherited from a base in an earlier module.
    used = {"core"} if module != "core" else set()

    def require(t):
        if not t:
            return
        if t.element:
            require(t.element)
        if t.of:
            used.add(t.of.module if t.kind in ("value", "enum") else t.of.source.module)

    for call in model.calls[module]:
        require(call.result)
        for p in call.params:
            require(p.type)
    for cls in model.classes.values():
        if cls.base and cls.source.module == module:
            used.add(cls.base.source.module)
    for value in model.values.values():
        if value.module == module:
            for field in value.fields:
                require(field.type)
    lines += [f'#include "lcv_{name}.hpp"' for name in sorted(used - {module})]
    lines += [""] + [f"#include <{h}>" for h in _includes(model, module)] + [""]
    if module == "core":
        major, minor, revision = model.headers.version
        lines += [f"static_assert(CV_VERSION_MAJOR == {major} && CV_VERSION_MINOR == {minor} && "
                  f"CV_VERSION_REVISION == {revision},",
                  '              "Rebuild OpenCV and regenerate LegoCV from the same pin");', ""]
    if module == "photo":
        lines += ["#include <mutex>", ""]
    classes = [c for c in model.classes.values() if c.source.module == module]
    for cls in classes:
        if cls.base:
            continue
        lifetime = ""
        if cls.cpp == "cv::FileStorage":
            lifetime = ", lcv::StorageOwner"
        if cls.cpp == "cv::ANNIndex":
            lifetime = ", lcv::SearchDimension"
        if cls.keeps_alive:
            lifetime = ", lcv::NodeOwner"
        lines += [f"struct {cls.handle} : lcv::Counted{lifetime} {{",
                  f"  cv::Ptr<{cls.cpp}> object;"]
        if cls.cpp == "cv::segmentation::IntelligentScissorsMB":
            lines.append("  cv::Rect bounds;")
        if cls.cpp == "cv::detail::Blender":
            lines.append("  cv::Rect prepared;")
        if cls.cpp == "cv::detail::Estimator":
            lines.append("  bool suppliedFocals = false;")
        if cls.cpp == "cv::Stitcher":
            lines += ["  bool hasTransform = false;", "  bool hasSeams = false;"]
        if cls.cpp == "cv::Tracker":
            # MIL dereferences its model in update. Neural trackers leave their
            # score uninitialized until a prediction has completed.
            lines += ["  bool initialized = false;", "  bool hasScore = false;"]
        lines += ["};", ""]
    lines += ["namespace lcv {", ""]
    if module == "photo":
        lines += ["// OpenCV 5.1 lazily fills process-wide RGB, XYZ and Lab caches",
                  "// without synchronization. Different model instances share these caches.",
                  "inline std::mutex colorSpaces;", ""]
    for cls in classes:
        lines.append(f"template <> struct Handle<{cls.cpp}> {{ using type = {cls.handle}; }};")
    for value in ordered_values(model):
        if value.module == module:
            lines += ["", _value_bridge(value).rstrip()]
    return "\n".join(lines + ["", "}  // namespace lcv", "", "#endif", ""])


def _checks(enum, values):
    scope = enum.name if enum.scoped else enum.name.rsplit(".", 1)[0]
    for constant in enum.constants:
        name = scope.replace(".", "::") + "::" + constant.name
        yield f"static_assert(static_cast<int64_t>({name}) == {values[constant.name]});"


def definitions(model, module):
    """Check all Swift raw values, including aliases and anonymous enums, in the real build."""
    lines = []
    for info in model.enums.values():
        if info.module == module:
            values = {c.name: v for _, v, constants in info.cases for c in constants}
            lines.extend(_checks(info.source, values))
    lines += [""]
    for cls in model.classes.values():
        if not cls.base and cls.source.module == module:
            lines.append(f"void {cls.handle}_free({cls.handle} *instance) noexcept {{ delete instance; }}")
    return "\n".join(lines) + "\n"


def _clone_fields(t, variable, depth=0):
    """Clone pixel storage inside a struct or an array of structs before passing it on."""
    # Bridge<UMat>::in has already copied its pixels.
    if t.cpp == "cv::Mat":
        yield f"{variable} = {variable}.clone();"
    elif t.kind == "list":
        item = f"element{depth}"
        fields = list(_clone_fields(t.element, item, depth + 1))
        if not fields:
            return
        yield f"for (auto &{item} : {variable}) {{"
        for line in fields:
            yield "  " + line
        yield "}"
    elif t.kind == "value":
        for field in t.of.fields:
            if field.type.contains_mat:
                yield from _clone_fields(field.type, variable + field.access, depth)


def _argument(p, declared, before, outputs):
    if p.fixed is not None:
        return p.fixed
    t, name = p.type, "arg_" + p.name
    local = "value_" + p.name
    if declared.type == "FileStorage" and declared.writable:
        # An override can bypass Algorithm.write and silently drop a write on closed storage.
        before.append(f"CV_Assert({name}->object->isOpened() && {name}->writing);")
    if t.is_mat and p.mode != "I":
        return f"lcv::arrayOrNone({name})" if p.nullable and p.mode == "IO" else name + "->m"
    if t.kind == "floatref":
        before.append(f"auto {local} = {name} ? cv::makePtr<float>(*{name}) : cv::Ptr<float>();")
        outputs.append((name, f"*{local}", True))
        return local
    if p.mode != "I":
        if p.mode == "O":
            before.append(f"{t.cpp} {local}{{}};")
        else:
            # UMat inputs already own a snapshot. Arrays of Mat need a private copy.
            copies = t.is_mat_list and t.element.cpp == "cv::Mat"
            expr = f"lcv::copies(*{name})" if copies else _input(t, "*" + name)
            if p.nullable:
                before.append(f"auto {local} = {name} ? {expr} : {t.cpp}();")
                outputs.append((name, _output(t, local), True))
                return f"({name} ? cv::_InputOutputArray({local}) : cv::_InputOutputArray())"
            before.append(f"auto {local} = {expr};")
            if t.contains_mat and not t.is_mat_list:
                before.extend(_clone_fields(t, local))
        outputs.append((name, _output(t, local), False))
        return ("&" if p.pointer else "") + local
    if p.fallback is not None:
        value = _input(t, name if t.kind in ("pointer", "object") else "*" + name)
        fallback = f"{t.cpp}({p.fallback})" if t.kind == "pointer" else p.fallback
        value = f"({name} ? {value} : {fallback})"
    elif p.nullable and t.cpp == "cv::Mat":
        value = f"lcv::matOrEmpty({name})"
    else:
        value = _input(t, name)
    if t.kind in ("value", "list"):
        # Some setters receive a non-const reference even though it is an input.
        before.append(f"auto {local} = {value};")
        if p.ownership == "clone" and not t.is_mat_list:
            before.extend(_clone_fields(t, local))
        return local
    return value + ".c_str()" if declared.type == "c_string" else value


def function(call):
    # Stage conversions before writing any out pointers. If one fails, C++ destroys all
    # temporary results and the caller still owns exactly what it did before this call.
    before, outputs = [], []
    owner, source = call.owner, call.source
    if owner and owner.cpp == "cv::ccm::ColorCorrectionModel":
        before.append("std::lock_guard<std::mutex> lock(lcv::colorSpaces);")
    if any(p.fallback is not None or p.fixed is not None for p in call.params):
        before.append("using namespace cv;")
        namespace = source.name.rsplit(".", 1)[0] if not owner else source.owner.rsplit(".", 1)[0]
        if namespace != "cv":
            before.append(f"using namespace {namespace.replace('.', '::')};")
    if call.constructor:
        name = f"cv::makePtr<{owner.cpp}>" if isinstance(owner, ClassInfo) else owner.cpp
    elif call.static:
        # transposeND forwards directly to transpose. The convenience functions in
        # imgproc/bindings.hpp copy these same vectors, but one dereferences front() for
        # an empty result. Give OpenCV the final vector type directly.
        name = {"cv.transposeND": "cv::transpose",
                "cv.HoughCirclesWithAccumulator": "cv::HoughCircles",
                "cv.HoughLinesWithAccumulator": "cv::HoughLines"}.get(source.name, source.name.replace(".", "::"))
    elif isinstance(owner, ValueInfo):
        before.append(f"auto self = lcv::in<{owner.cpp}>({'*' if call.mutating else ''}instance);")
        if call.mutating:
            outputs.append(("instance", _output(owner.type(), "self"), False))
        name = "self." + source.simple_name
    else:
        name = f"lcv::ref<{owner.cpp}>(instance).{source.simple_name}"
    if call.initial_guess and source.name in ("cv.solvePnPRansac", "cv.fisheye.solvePnPRansac"):
        # solvePnPRansac calls create(3, 1, CV_64F) before reading the guess. Any other
        # layout would be replaced by an uninitialized buffer. Normalize valid vectors.
        for vector in ("arg_rvec->m", "arg_tvec->m"):
            before += [f"CV_Assert(({vector}.type() == CV_32F || {vector}.type() == CV_64F) &&"
                       f" {vector}.checkVector(1) == 3);",
                       f"{vector}.reshape(1, 3).convertTo({vector}, CV_64F);"]
    if call.requires_filesystem:
        # OpenCV's disabled file readers and writers can silently return success.
        # The public filesystem API throws StsNotImplemented for that same build.
        before.append('(void)cv::utils::fs::exists(".");')
    args = [_argument(p, a, before, outputs) for p, a in zip(call.params, source.arguments)]
    if source.owner in ("cv.FileStorage", "cv.FileNode") or any(a.type == "FileStorage" for a in source.arguments):
        # Reject the entire request before opening a file or writing any items of a sequence.
        for p in call.inputs:
            if p.type.swift == "String":
                before.append(f"CV_Assert(lcv::validFileText(arg_{p.name}));")
            elif p.type.swift == "[String]":
                before.append(f"CV_Assert(lcv::validFileText(value_{p.name}));")
    if source.name == "cv.broadcast" and call.params[1].type.kind == "list":
        # InputArray loses the element type of an empty vector. Mat keeps it for a scalar shape.
        args[1] = f"cv::Mat({args[1]})"
    if source.name in ("cv.imencodeanimation", "cv.imwriteanimation"):
        before.append("lcv::prepareFrames(value_animation.frames);")
    if source.name in ("cv.imencodemulti", "cv.imwritemulti"):
        before.append(f"lcv::preparePages({args[0]}, {args[1]});")
    if source.name in ("cv.segmentation.IntelligentScissorsMB.applyImage",
                       "cv.segmentation.IntelligentScissorsMB.applyImageFeatures"):
        before.append("instance->bounds = {};")
    if source.name == "cv.Tracker.init":
        before.append("instance->initialized = instance->hasScore = false;")
    if call.checks:
        converted = {p.name: arg for p, arg in zip(call.params, args)}
        before.extend(f"CV_Assert({Template(check).substitute(converted)});" for check in call.checks)
    if source.name in ("cv.FileStorage.open", "cv.FileStorage.release", "cv.FileStorage.releaseAndGetString"):
        # A rejected call leaves the current reader and its nodes intact.
        before.append("instance->invalidate();")
    if source.name in ("cv.Stitcher.estimateTransform", "cv.Stitcher.stitch"):
        before.append("instance->hasTransform = instance->hasSeams = false;")
    if source.name == "cv.Stitcher.composePanorama":
        # OpenCV consumes seam_est_imgs_. Only the overload with replacement
        # images can replenish it without another call to estimateTransform.
        if len(args) == 2:
            before += ["if (!value_images.empty())",
                       "  for (int i : instance->object->component()) CV_Assert(size_t(i) < value_images.size());"]
        before.append("instance->hasSeams = false;")
    if source.name == "cv.detail.Estimator.operator ()":
        before += ["if (auto *adjuster = dynamic_cast<cv::detail::BundleAdjusterBase *>(instance->object.get()))",
                   "  CV_Assert(lcv::validCorrespondences(value_features, value_pairwise_matches, adjuster->confThresh()));"]
    if source.name == "cv.detail.ExposureCompensator.apply":
        # Only the scalar implementation indexes gains without bounds checks.
        before += ["if (auto *gain = dynamic_cast<cv::detail::GainCompensator *>(instance->object.get()))",
                   "  CV_Assert(size_t(arg_index) < gain->gains().size());"]
    if source.name == "cv.MatShape.erase":
        before.append("CV_Assert(arg_index >= 0 && arg_index < self.dims);")
        args = ["self.begin() + arg_index"]
    if source.name == "cv.VideoCapture.waitAny":
        # waitAny dereferences every backend pointer, even for an unopened capture.
        before.append("for (const auto &stream : value_streams) CV_Assert(stream.isOpened());")
    if source.name == "cv.batchDistance":
        # OpenCV asserts that nidx.needed() == (K > 0), even for a fresh empty Mat.
        before.append("if (arg_K <= 0) arg_nidx->m.release();")
        args[4] = "(arg_K > 0 ? cv::_OutputArray(arg_nidx->m) : cv::_OutputArray())"
    if source.name == "cv.thresholdWithMask":
        # OpenCV 5.1.0 uses an unmasked fill or copy outside the integer range.
        # Triangle can choose an endpoint regardless of the supplied threshold.
        before += [f"const int depth = {args[0]}.depth();",
                   f"const bool stage = !{args[2]}.empty() && !(arg_type & cv::THRESH_DRYRUN) && (",
                   "    (arg_type & cv::THRESH_TRIANGLE) ||",
                   "    (depth == CV_8U && (arg_thresh < 0 || arg_thresh >= 255)) ||",
                   "    (depth == CV_16U && (arg_thresh < 0 || arg_thresh >= 65535)) ||",
                   "    (depth == CV_16S && (arg_thresh < -32768 || arg_thresh >= 32767)));",
                   "cv::Mat temporary;",
                   "if (stage) temporary.create(arg_dst->m.size(), arg_dst->m.type());"]
        args[1] = "(stage ? temporary : arg_dst->m)"
    if source.name == "cv.dnn.Layer.finalize":
        # Without the explicit array view C++ picks a deprecated vector overload.
        args[0] = f"cv::_InputArray({args[0]})"
    if call.constructor and owner.cpp == "cv::detail::SphericalProjector":
        before += [f"auto projector = {name}();", f"projector->scale = {args[0]};",
                   f"projector->setCameraParams({args[1]}, {args[2]});"]
        expression = "std::move(projector)"
    else:
        expression = f"{name}({', '.join(args)})"
    if call.accessor == "get":
        expression = name
    elif call.accessor == "set":
        expression = name + " = " + args[0]
    if source.name == "cv.FileNode.name":
        # A nameless node stores its value where a named node stores a key offset.
        expression = f"lcv::ref<cv::FileNode>(instance).isNamed() ? {expression} : std::string()"
    if call.constructor:
        expression = "auto returned = " + expression
        t = owner.type(True) if isinstance(owner, ClassInfo) else owner.type()
        outputs.append(("result", _output(t, "returned"), False))
    elif call.fluent:
        expression = f"lcv::returnsItself<{owner.cpp}>({expression})"
    elif call.result:
        if call.result.is_mat:
            expression = f"lcv::assign(result, {expression})"
        else:
            expression = "auto returned = " + expression
            outputs.append(("result", _output(call.result, "returned"), False))
    body = before
    body.append(expression + ";")
    if source.name == "cv.thresholdWithMask":
        body.append(f"if (stage) temporary.copyTo(arg_dst->m, {args[2]});")
    if source.name == "cv.FileStorage.root":
        body.append("CV_Assert(!returned.empty());")
    if call.empty_on_failure:
        body.append("if (!returned) {")
        body.extend(f"  arg_{p.name}->m.release();" for p in call.empty_on_failure)
        body.append("}")
    if source.name == "cv.FileStorage.open":
        body.append("instance->setMode(arg_flags);")
    elif source.name == "cv.FileStorage.startWriteStruct":
        body.append("++instance->structures;")
    elif source.name == "cv.FileStorage.endWriteStruct":
        body.append("--instance->structures;")
    if source.name == "cv.segmentation.IntelligentScissorsMB.applyImage":
        body.append("instance->bounds = cv::Rect(cv::Point(), lcv::mat(arg_image).size());")
    if source.name == "cv.segmentation.IntelligentScissorsMB.applyImageFeatures":
        # At least one feature or the optional image is present after a successful call.
        body += ["for (auto *input : {arg_non_edge, arg_gradient_direction, arg_gradient_magnitude, arg_image})",
                 "  if (input && !input->m.empty()) {",
                 "    instance->bounds = cv::Rect(cv::Point(), input->m.size());",
                 "    break;",
                 "  }"]
    if source.name == "cv.detail.Blender.prepare":
        roi = "value_dst_roi" if len(args) == 1 else "cv::detail::resultRoi(value_corners, value_sizes)"
        body.append(f"instance->prepared = {roi};")
    if source.name == "cv.detail.Blender.blend":
        body.append("instance->prepared = {};")
    if source.name in ("cv.Stitcher.estimateTransform", "cv.Stitcher.stitch"):
        body.append("instance->hasTransform = returned == cv::Stitcher::OK;")
        if source.name == "cv.Stitcher.estimateTransform":
            body.append("instance->hasSeams = instance->hasTransform;")
    if source.name == "cv.Tracker.init":
        body.append("instance->initialized = true;")
    if source.name == "cv.Tracker.update":
        body.append("instance->hasScore = true;")
    conversion = any("results" in v for _, v, _ in outputs)
    if conversion:
        body.append("lcv::Results results;")
    for p, value, conditional in outputs:
        if conditional:
            body.append(f"auto out_{p} = {p} ? {value} : std::decay_t<decltype({value})>{{}};")
        else:
            body.append(f"auto out_{p} = {value};")
    if source.name == "cv.detail.HomographyBasedEstimator.HomographyBasedEstimator":
        body.append("out_result->suppliedFocals = arg_is_focals_estimated;")
    if source.name == "cv.FileStorage.FileStorage" and args:
        body.append("out_result->setMode(arg_flags);")
    if call.result and call.result.kind == "object" and call.result.of.keeps_alive:
        if owner.keeps_alive:
            body.append("static_cast<lcv::NodeOwner &>(*out_result) = *instance;")
        else:
            body.append("out_result->retain(*instance, instance->object);")
    if source.name == "cv.ANNIndex.create":
        body.append("out_result->dimension = arg_dim;")
    if conversion:
        body.append("results.commit();")
    for p, value, conditional in outputs:
        body.append(f"if ({p}) *{p} = out_{p};" if conditional else f"*{p} = out_{p};")
    return "\n".join([_signature(call) + " noexcept {", "  return lcv::guard([&] {"] +
                     ["    " + line for line in body] + ["  });", "}", ""])


def files(model):
    yield "include/Generated/lcv_generated.h", header(model)
    for module, calls in model.calls.items():
        yield f"Generated/lcv_{module}.hpp", bridge(model, module)
        start = f'#include "lcv_{module}.hpp"\n\n'
        for i in range(0, max(1, len(calls)), 80):
            contents = [start, definitions(model, module)] if i == 0 else [start]
            contents.extend(function(c) for c in calls[i:i+80])
            yield f"Generated/lcv_{module}_{i//80 + 1}.cpp", "\n".join(contents)
