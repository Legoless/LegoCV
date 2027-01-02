"""Emit the private C API and the C++ that calls OpenCV."""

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
    if module in ("imgcodecs", "videoio"):
        lines.append(f'#include "lcv_{module}_inputs.hpp"')
    if module == "ptcloud":
        lines.append('#include "lcv_point_cloud.hpp"')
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
            lines += ["  bool hasTransform = false;", "  bool hasSeams = false;", "  std::vector<cv::Size> sizes;"]
        if cls.cpp == "cv::VideoWriter":
            lines.append("  lcv::WriterInput input;")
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
    if p.layout:
        before.append(f"auto {local} = {value};")
        before.append(f"if (!{local}.isContinuous()) {local} = {local}.clone();")
        if p.layout == "triples":
            before.append(f"if ({local}.cols == 1 && {local}.channels() == 3) {local} = {local}.reshape(3, 1);")
        return local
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
        if source.name in ("cv.FileStorage.open", "cv.FileStorage.release", "cv.FileStorage.releaseAndGetString"):
            before.append("instance->invalidate();")
        if source.name == "cv.FileStorage.endWriteStruct":
            before.append("CV_Assert(instance->structures > 0);")
        name = f"lcv::ref<{owner.cpp}>(instance).{source.simple_name}"
    if call.initial_guess and source.name in ("cv.solvePnPRansac", "cv.fisheye.solvePnPRansac"):
        # solvePnPRansac calls create(3, 1, CV_64F) before reading the guess. Any other
        # layout would be replaced by an uninitialized buffer. Normalize valid vectors.
        for vector in ("arg_rvec->m", "arg_tvec->m"):
            before += [f"CV_Assert(({vector}.type() == CV_32F || {vector}.type() == CV_64F) &&"
                       f" {vector}.checkVector(1, -1, false) == 3);",
                       f"if (!{vector}.isContinuous()) {vector} = {vector}.clone();",
                       f"{vector}.reshape(1, 3).convertTo({vector}, CV_64F);"]
    if call.requires_filesystem:
        # OpenCV's disabled file readers and writers can silently return success.
        # The public filesystem API throws StsNotImplemented for that same build.
        before.append('(void)cv::utils::fs::exists(".");')
    args = [_argument(p, a, before, outputs) for p, a in zip(call.params, source.arguments)]
    if source.name in ("cv.imencodeanimation", "cv.imwriteanimation"):
        before += ["lcv::prepareFrames(value_animation.frames);", f"lcv::prepareStill({args[0]}, value_animation);"]
    if source.name in ("cv.imencodemulti", "cv.imwritemulti"):
        before.append(f"lcv::preparePages({args[0]}, {args[1]});")
    if source.name in ("cv.imencode", "cv.imwrite", "cv.imencodeWithMetadata", "cv.imwriteWithMetadata"):
        args[1] = f"lcv::prepareRows({args[0]}, {args[1]})"
    if source.name in ("cv.segmentation.IntelligentScissorsMB.applyImage",
                       "cv.segmentation.IntelligentScissorsMB.applyImageFeatures"):
        before.append("instance->bounds = {};")
    if source.name == "cv.Tracker.init":
        before.append("instance->initialized = instance->hasScore = false;")
    before.extend(f"CV_Assert({check});" for check in call.checks)
    if source.name in ("cv.imencodeWithMetadata", "cv.imwriteWithMetadata"):
        before.append(f"lcv::terminateText({args[0]}, value_metadataTypes, value_metadata);")
    read_image = source.name in ("cv.imread", "cv.imreadWithMetadata", "cv.imdecode", "cv.imdecodeWithMetadata",
                                 "cv.imreadmulti", "cv.imdecodemulti")
    preallocated = source.name == "cv.imread" and any(p.name == "dst" for p in call.params)
    if read_image:
        first = ""
        if source.name == "cv.imdecodemulti":
            first = ", value_range.start"
        elif source.name == "cv.imreadmulti" and len(args) == 5:
            first = ", arg_start"
        before.append(f"lcv::PngRead png({args[0]}, arg_flags{first});")
        if first:
            before.append("png.includePrefix(value_range);" if "range" in first else
                          "png.includePrefix(arg_start, arg_count);")
    if preallocated:
        # A decoder can write as much as the distance to the next row, even if there is only one.
        before += ["if (arg_dst->m.rows == 1 && arg_dst->m.step[0] != arg_dst->m.cols * arg_dst->m.elemSize())"
                   " arg_dst->m = arg_dst->m.clone();", "cv::Mat gray;"]
        args[1] = "png.expand ? gray : arg_dst->m"
    if source.name == "cv.VideoWriter.write":
        # The image-sequence writer delegates to imwrite, so apply the same row handling.
        args[0] = f"instance->input.suffix.empty() ? {args[0]} : lcv::prepareRows(instance->input.suffix, {args[0]})"
    if source.name == "cv.VideoCapture.retrieve":
        # The Motion JPEG reader has an invalid iterator until the first frame. Setting the position
        # repairs it, and then OpenCV reports that there is no frame yet.
        before += ["auto &capture = *instance->object;",
                   "if (capture.isOpened() && capture.get(cv::CAP_PROP_BACKEND) == cv::CAP_OPENCV_MJPEG &&"
                   " capture.get(cv::CAP_PROP_POS_FRAMES) == 0)",
                   "  capture.set(cv::CAP_PROP_POS_FRAMES, 0);"]
    if source.name == "cv.CalibrateCRF.process":
        before.append("lcv::removePadding(value_src);")
    if source.name in ("cv.Stitcher.estimateTransform", "cv.Stitcher.stitch"):
        before.append("instance->hasTransform = instance->hasSeams = false;")
    if source.name == "cv.Stitcher.composePanorama":
        # OpenCV consumes seam_est_imgs_. Only the overload with replacement
        # images can replenish it without another call to estimateTransform.
        before.append("instance->hasSeams = false;")
    if source.name == "cv.detail.Estimator.operator ()":
        before += ["if (auto *adjuster = dynamic_cast<cv::detail::BundleAdjusterBase *>(instance->object.get()))",
                   "  CV_Assert(lcv::validCorrespondences(value_features, value_pairwise_matches, adjuster->confThresh()));"]
    if source.name == "cv.detail.FeaturesMatcher.operator ()":
        before.append("if (dynamic_cast<cv::detail::BestOf2NearestMatcher *>(instance->object.get())) {")
        if call.params[0].name == "features":
            before.append("  for (auto &image : value_features) lcv::padDescriptors(image);")
        else:
            # The form with a list skips images without features. FLANN dereferences null for them.
            before += ["  lcv::padDescriptors(value_features1);", "  lcv::padDescriptors(value_features2);",
                       "  if (value_features1.keypoints.empty() || value_features2.keypoints.empty())",
                       "    value_features1.descriptors = value_features2.descriptors = cv::UMat();"]
        before.append("}")
    if source.name == "cv.detail.ExposureCompensator.apply":
        # Only the scalar implementation indexes gains without bounds checks.
        before += ["if (auto *gain = dynamic_cast<cv::detail::GainCompensator *>(instance->object.get()))",
                   "  CV_Assert(size_t(arg_index) < gain->gains().size());"]
    point_writer = source.name in ("cv.saveMesh", "cv.savePointCloud")
    if point_writer:
        before.append(f"lcv::PointCloudOutput value_filename({args[0]});")
        args[0] = "value_filename.path()"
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
    if source.name == "cv.warpFrame":
        # With no image OpenCV leaves the image type at -1 but still creates a requested output.
        before.append("const bool depthOnly = lcv::mat(arg_image).empty();")
        before.append("if (depthOnly) arg_warpedImage->m.release();")
        args[6] = "(depthOnly ? cv::noArray() : cv::_InputOutputArray(arg_warpedImage->m))"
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
    if read_image:
        if preallocated:
            body.append("png.finish(gray, arg_dst->m);")
        elif source.name in ("cv.imreadmulti", "cv.imdecodemulti"):
            body.append("png.finish(value_mats, returned);")
        else:
            body.append("png.finish(result->m);")
    if point_writer:
        counts = ["lcv::mat(arg_vertices).total()", "lcv::matOrEmpty(arg_normals).total()"]
        if source.name == "cv.saveMesh":
            counts += ["value_indices.size()", "lcv::matOrEmpty(arg_texCoords).total()"]
        body.append(f"value_filename.commit({', '.join(counts)});")
    if call.empty_on_failure:
        body.append("if (!returned) {")
        body.extend(f"  arg_{p.name}->m.release();" for p in call.empty_on_failure)
        body.append("}")
    if source.name == "cv.FileStorage.startWriteStruct":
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
    if source.name == "cv.detail.Timelapser.initialize":
        # cv::UMat::create keeps the last frame if the size is the same, and never clears a new one.
        body.append("cv::UMat(instance->object->getDst()).setTo(cv::Scalar::all(0));")
    if source.name == "cv.detail.Blender.prepare":
        roi = "value_dst_roi" if len(args) == 1 else "cv::detail::resultRoi(value_corners, value_sizes)"
        body.append(f"instance->prepared = {roi};")
    if source.name == "cv.detail.Blender.blend":
        body.append("instance->prepared = {};")
    if source.name in ("cv.Stitcher.estimateTransform", "cv.Stitcher.stitch"):
        body += ["instance->hasTransform = returned == cv::Stitcher::OK;", "instance->sizes.clear();",
                 "for (const auto &image : value_images) instance->sizes.push_back(image.size());"]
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
    if call.result and call.result.kind == "object" and call.result.of.keeps_alive:
        if owner.keeps_alive:
            body.append("static_cast<lcv::NodeOwner &>(*out_result) = *instance;")
        else:
            body.append("out_result->retain(*instance, instance->object);")
    if source.name == "cv.VideoWriter.VideoWriter" and args:
        body.append("out_result->input.open(*out_result->object, value_frameSize, lcv::in<std::string>(arg_filename));")
    if source.name == "cv.VideoWriter.open":
        body.append("if (returned) instance->input.open(*instance->object, value_frameSize, lcv::in<std::string>(arg_filename));")
    if source.name == "cv.VideoWriter.write":
        body.append("if (returned) instance->input.record(*instance->object, lcv::mat(arg_image));")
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
        # A second form of a call belongs in the same file and doesn't move later calls.
        groups = []
        for call in calls:
            if not call.initial_guess:
                groups.append([])
            groups[-1].append(call)
        for i in range(0, max(1, len(groups)), 80):
            contents = [start, definitions(model, module)] if i == 0 else [start]
            contents.extend(function(c) for group in groups[i:i+80] for c in group)
            yield f"Generated/lcv_{module}_{i//80 + 1}.cpp", "\n".join(contents)
