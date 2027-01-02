"""Generator invariants, using the same pinned source as a real generation."""

from collections import Counter
import dataclasses
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tests")]

import generate
import plain
from lcvgen import coverage, cpp, docs, headers, inventory, model, naming, source, swift


def checkout_path(root):
    """Match the checkout at a path boundary, avoiding divisions and relative paths in comments."""
    return re.compile(rf"(?<![\w.]){re.escape(str(root))}(?![\w.-])")


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = source.Pin()
        src = source.find_source(pin)
        parsed = headers.Headers(source.load_header_parser(src), src, pin, pin.modules, source.module_headers)
        cls.pin, cls.src, cls.parsed = pin, src, parsed
        cls.all = model.Model(parsed, model.Overrides(HERE / "overrides"), pin.modules)
        cls.api = model.Model(parsed, model.Overrides(HERE / "overrides"), ["core", "imgproc"])

    def test_each_declaration_has_a_disposition(self):
        for module in self.pin.modules:
            expected = Counter()
            for kind, declarations in (("class", self.parsed.classes), ("enum", self.parsed.enums),
                                       ("function", self.parsed.functions)):
                expected[kind] = sum(d.module == module for d in declarations)
            actual = Counter(i.kind for i in self.all.items if i.module == module and i.kind != "property")
            self.assertEqual(+expected, actual, module)  # Drop zero counts on Python 3.9 as well.
        for api in (self.api, self.all):
            for item in api.items:
                self.assertIn(item.state, ("available", "excluded", "missing"))
                if item.state != "available":
                    self.assertTrue(item.reason, item.name)
        self.assertEqual([i.name for i in self.api.items if i.state == "missing"], [])

    def test_coverage_distinguishes_redundant_overloads_from_lost_capabilities(self):
        report = coverage.report(self.all, self.pin, HERE / "overrides")
        self.assertNotIn("Use Layer.forward", report)
        section = report.split("## Missing in the all-module plan")[1].split("## Binding notes")[0]
        self.assertIn("### Redundant overloads", section)
        redundant, gaps = section.split("### Missing capabilities")
        rows = lambda text: re.findall(r"^\| \w+ \| `([^`]+)` \|", text, re.M)
        missing = [i.name for i in self.all.items if i.state == "missing" and i.kind != "property"]
        self.assertCountEqual(rows(redundant) + rows(gaps), missing)
        self.assertEqual({name.split("(")[0] for name in rows(redundant)}, {
            "cv.dnn.Net.getLayer", "cv.dnn.TextDetectionModel.detect",
            "cv.dnn.TextDetectionModel.detectTextRectangles", "cv.dnn.blobFromImageWithParams",
            "cv.dnn.blobFromImagesWithParams"})
        for detail in ("forwardAndRetrieve", "profiling"):
            self.assertIn(detail, gaps)
        for name in ("cv.fisheye.stereoCalibrate", "cv.estimateAffine3D", "cv.Octree.radiusNNSearch",
                     "cv.detail.resultRoi", "cv.imread"):
            self.assertNotIn(name, section)
        self.assertIn("cv.Octree.KNNSearch(Point3f query, int K, Mat points, Mat colors", report.split("## Missing in")[0])
        self.assertNotIn("in Swift it is the same call", section)

    def test_declarations_behind_opencv_macros_are_parsed(self):
        names = {c.name for c in self.parsed.classes}
        self.assertLessEqual({"cv.FlannBasedMatcher", "cv.DISK", "cv.XFeat"}, names)
        creates = [f for f in self.parsed.functions if f.name == "cv.LightGlueMatcher.create"]
        self.assertEqual([f.arguments[0].type for f in creates], ["String", "vector_uchar"])
        for tracker in ("TrackerDaSiamRPN", "TrackerNano", "TrackerVit"):
            self.assertEqual(sum(f.name == f"cv.{tracker}.create" for f in self.parsed.functions), 2, tracker)
        self.assertTrue(any(f.name == "cv.mcc.CCheckerDetector.setUseDnnModel" for f in self.parsed.functions))

    def test_fields_and_getters_that_hdr_parser_drops(self):
        fields = {f.name: f.type.swift for f in self.all.values["cv.Filter2DParams"].fields}
        self.assertEqual(fields["borderValue"], "Scalar")
        board = {c.name: c.result.swift for c in self.all.classes["cv.aruco.CharucoBoard"].functions if c.result}
        self.assertEqual(board["getNearestMarkerIdx"], "[[Int]]")
        self.assertEqual(board["getNearestMarkerCorners"], "[[Int]]")

    def test_a_dropped_declaration_stops_generation(self):
        inventory.check(self.src, self.pin.modules, self.parsed.functions, self.parsed.classes)
        kept = [f for f in self.parsed.functions if f.name != "cv.Canny"]
        with self.assertRaisesRegex(SystemExit, r"imgproc.hpp: 2 marked as the function Canny, 0 parsed"):
            inventory.check(self.src, self.pin.modules, kept, self.parsed.classes)
        classes = [dataclasses.replace(c, properties=c.properties[1:]) if c.name == "cv.Filter2DParams" else c
                   for c in self.parsed.classes]
        with self.assertRaisesRegex(SystemExit, "1 marked as the field anchorX, 0 parsed"):
            inventory.check(self.src, self.pin.modules, self.parsed.functions, classes)

    def test_marks_are_counted_without_the_parser(self):
        text = """
            #define CV_WRAP
            // CV_EXPORTS_W void commentedOut();
            class CV_EXPORTS_W Forward;
            #ifdef SOMETHING_UNKNOWN
            class CV_EXPORTS_W_SIMPLE Hidden : public Base {
              CV_WRAP Hidden(int size = max(1, 2)) : n(size) {}
              CV_WRAP virtual ~Hidden() {}
              CV_WRAP_AS(call) CV_WRAP void operator()(const std::map<int, int>& table);
              CV_PROP_RW std::map<int, int> a, b;
              CV_PROP_RW Scalar color = Scalar(1, 2);
              CV_PROP int getLate() const;
            };
            #endif
            CV_EXPORTS_AS(other) Ptr<Hidden> make(const String& text = "a;b{", int n = 1);
        """
        self.assertEqual(inventory.marks(text), Counter({
            ("class", "Hidden"): 1, ("function", "Hidden"): 1, ("function", "operator ()"): 1, ("field", "a"): 1,
            ("field", "b"): 1, ("field", "color"): 1, ("function", "getLate"): 1, ("function", "make"): 1}))

    def test_cuda_declarations_are_accounted_for(self):
        gpu = [i for i in self.all.items if i.name.startswith("cv.cuda.")]
        self.assertEqual({i.module for i in gpu}, {"core", "photo"})
        self.assertTrue(any(i.name == "cv.cuda.GpuMat" for i in gpu))
        self.assertTrue(all(i.state == "excluded" and "CUDA" in i.reason for i in gpu))

    def test_excludes_only_the_window_part_of_ptcloud(self):
        items = [i for i in self.all.items if i.module == "ptcloud"]
        viz = [i for i in items if i.name.startswith("cv.viz3d.")]
        self.assertTrue(viz)
        self.assertTrue(all(i.state == "excluded" and "highgui" in i.reason for i in viz))
        self.assertTrue(any(i.name == "cv.Octree" and i.state == "available" for i in items))
        self.assertNotIn("viz3d.hpp", cpp.bridge(self.all, "ptcloud"))

    def test_no_local_paths_or_personal_contact_details_in_all_module_output(self):
        checkout = checkout_path(source.ROOT)
        for path, data in generate.generate(self.all, self.pin, self.src).items():
            self.assertIsNone(checkout.search(data), path)
            self.assertIsNone(re.search(r"[\w.+-]+@[\w.-]+\.\w+", data), path)

    def test_short_checkout_path_in_a_container(self):
        checkout = checkout_path(Path("/src"))
        self.assertIsNone(checkout.search("src1/src2 width/src.cols modules/3d/src/solvepnp.cpp"))
        self.assertIsNotNone(checkout.search('file "/src/local/opencv"'))
        self.assertIsNotNone(checkout.search("/src"))

    def test_every_licence_in_the_headers_is_kept(self):
        # Comments that mention a licence for another reason, as the reference for a formula or a removed function.
        other = {"modules/imgproc/include/opencv2/imgproc.hpp": "Line segment detector",
                 "modules/dnn/include/opencv2/dnn/all_layers.hpp": "normalization layer",
                 "modules/dnn/include/opencv2/dnn/dnn.hpp": "Set preprocessing parameters"}
        files = generate.generate(self.all, self.pin, self.src)
        collected = files[Path("Scripts/generate/OpenCV-NOTICES.txt")]
        paths = set(re.findall(r"^modules/\S+$", collected, re.M))
        self.assertGreater(len(paths), 60)
        for path in sorted(paths):
            comments = re.findall(r"/\*.*?\*/|(?:^[ \t]*//[^\n]*\n)+", (self.src / path).read_text(encoding="utf-8"), re.M | re.S)
            found = [c for c in comments if re.search(r"copyright|licen[cs]e|warrant|permission is|redistribut", c, re.I)
                     and other.get(path, "\0") not in c]
            self.assertTrue(found, path)
            for comment in found:
                for line in re.sub(r"[ \t]+<\S+@\S+>", "", comment).splitlines():
                    self.assertTrue(line.rstrip() in collected, (path, line))
        # The documentation in these files comes from a header under another licence, which asks for its full text.
        for path, data in files.items():
            if "objdetect" in path.name.lower() and path.suffix in (".h", ".cpp", ".swift"):
                for words in ("Copyright (c) 2018 Pedro Diamel", "and this permission notice shall be included in all"):
                    self.assertTrue(words in data, path)

    def test_compilation_checks_the_pinned_release(self):
        major, minor, revision = self.pin.version.split(".")
        header = cpp.bridge(self.api, "core")
        for field, value in (("MAJOR", major), ("MINOR", minor), ("REVISION", revision)):
            self.assertIn(f"CV_VERSION_{field} == {value}", header)

    def test_anonymous_constants_have_types_and_keep_every_alias(self):
        raw = [i.name for i in self.all.items if i.kind == "enum" and i.state == "available"
               and "<unnamed>" in i.name]
        self.assertEqual(raw, [])
        fisheye = self.all.enums["cv.fisheye.CalibrationFlags"]
        self.assertTrue(fisheye.options)
        self.assertEqual(len(fisheye.by_constant), 12)
        self.assertIn("cv::fisheye::CALIB_FIX_FOCAL_LENGTH", cpp.definitions(self.all, "calib"))
        self.assertIn("cv::CALIB_FIX_FOCAL_LENGTH", cpp.definitions(self.all, "calib"))

    def test_constants_match_a_second_reading_of_the_headers(self):
        paths = (p for module in self.pin.modules for p, _ in source.module_headers(self.src, module))
        independent = Counter(plain.Headers(paths).enums)
        parsed = Counter((e.name, e.scoped, tuple(c.name for c in e.constants)) for e in self.parsed.enums)
        self.assertEqual(independent - parsed, Counter())
        self.assertEqual(parsed - independent, Counter())

        # Count aliases separately, including the same name in different C++ scopes.
        expected = Counter()
        dispositions = [i for i in self.all.items if i.kind == "enum"]
        self.assertEqual(len(dispositions), len(self.all.input_enums))
        excluded = {name for name, _ in self.all.excluded_constants}
        for enum, item in zip(self.all.input_enums, dispositions):
            if item.state == "available":
                scope = enum.name if enum.scoped else enum.name.rsplit(".", 1)[0]
                expected.update(scope.replace(".", "::") + "::" + c.name for c in enum.constants
                                if enum.name + "." + c.name not in excluded)
        definitions = "\n".join(cpp.definitions(self.all, m) for m in self.all.generated)
        self.assertEqual(Counter(re.findall(r"static_assert\(static_cast<int64_t>\(([\w:]+)\)", definitions)), expected)
        cases = Counter()
        for path, data in swift.files(self.all):
            if "Enums" in path:
                for names in re.findall(r"^ */// ((?:`\w+`(?:, )?)+)\n *(?:case |public static )", data, re.M):
                    cases.update(re.findall(r"`(\w+)`", names))
        self.assertEqual(cases, Counter(name.rsplit("::", 1)[1] for name in expected.elements()))

    def test_every_enum_kind_is_reviewed(self):
        for name in ("cv.SeamlessCloneFlags", "cv.ImwriteFlags", "cv.ImwriteTiffCompressionFlags", "cv.RotateFlags"):
            self.assertFalse(self.all.enums[name].options, name)
        for name in ("cv.ImreadModes", "cv.DrawMatchesFlags", "cv.PCA.Flags", "cv.VideoCaptureOBSensorGenerators"):
            self.assertTrue(self.all.enums[name].options, name)
        self.assertEqual(self.all.overrides.enums,
                         {k: "options" if e.options else "enum" for k, e in self.all.enums.items()})

    def test_unclassified_and_unknown_enum_kinds_stop_generation(self):
        for kind in (None, "optons"):
            overrides = model.Overrides(HERE / "overrides")
            if kind is None:
                del overrides.enums["cv.RotateFlags"]
            else:
                overrides.enums["cv.RotateFlags"] = kind
            with self.subTest(kind), self.assertRaisesRegex(SystemExit, "cv.RotateFlags.*enum.*options"):
                model.Model(self.parsed, overrides, self.pin.modules)

    def test_usac_default_is_distinct_from_omitting_the_method(self):
        names = self.all.enums["cv.RobustEstimationMethod"].by_constant
        self.assertEqual(names["USAC_DEFAULT"], "usacDefault")
        self.assertEqual(names["USAC_PARALLEL"], "usacParallel")
        self.assertTrue(all(case.startswith("usac") for key, case in names.items() if key.startswith("USAC_")))
        homography = next(c for c in self.all.calls["geometry"] if c.name == "findHomography")
        method = next(p for p in homography.inputs if p.name == "method")
        self.assertEqual((method.default, method.fallback), ("nil", "0"))

    def test_adding_a_constant_does_not_rename_its_neighbours(self):
        enum = self.all.enums["cv.PCA.Flags"].source
        extended = dataclasses.replace(enum, constants=enum.constants + [headers.Constant("ANOTHER_FLAG", "4")])
        names = self.all._case_names(extended)
        self.assertEqual(names["DATA_AS_ROW"], "row")
        self.assertEqual(names["DATA_AS_COL"], "col")
        self.assertEqual(names["ANOTHER_FLAG"], "anotherFlag")

    def test_header_constants_and_approved_defaults(self):
        self.assertEqual(self.api.enums["cv.ColorConversionCodes"].by_constant["COLOR_BGR2GRAY"], "bgr2gray")
        self.assertIn("cv::COLOR_BGR2GRAY", cpp.definitions(self.api, "imgproc"))
        self.assertEqual(self.api.swift_path("cv.Range"), "CV.Range")
        self.assertEqual(self.all.swift_path("cv.aruco.Board"), "CV.aruco.Board")
        self.assertEqual(self.all.classes["cv.ORB"].base.swift, "Feature2D")
        self.assertEqual(self.all.classes["cv.ORB"].root.swift, "Algorithm")
        self.assertIn("cv.DistanceTypes", self.api.enums)
        self.assertIn("cv.utils.logging.LogLevel", self.api.enums)
        for api in (self.api, self.all):
            for calls in api.calls.values():
                for call in calls:
                    for raw, param in zip(call.source.arguments, call.params):
                        if raw.default and param.mode == "I" and param.fixed is None:
                            required = param.name in api.overrides.required.get(call.source.name, [])
                            self.assertEqual(param.default is None, required, (call.c, param.name, raw.default))

    def test_c_symbols_and_swift_overloads(self):
        for api in (self.api, self.all):
            names, signatures = set(), set()
            for calls in api.calls.values():
                for call in calls:
                    self.assertNotIn(call.c, names)
                    names.add(call.c)
                    self.assertTrue(call.c.startswith("lcv_"))
                    scope = call.owner.swift if call.owner else api.swift_path(call.source.name.rsplit(".", 1)[0])
                    for form in call.forms():
                        signature = scope, call.static, call.name, tuple((label, t) for label, t, _ in form)
                        self.assertNotIn(signature, signatures)
                        signatures.add(signature)
        self.assertTrue(model._overlap((("_", "Mat", False), ("mask", "Mat", True)), (("_", "Mat", False),)))
        self.assertFalse(model._overlap((("_", "Mat", False),), (("mask", "Mat", True),)))

    def test_count_markers_are_not_operations(self):
        for enum, marker in [("cv.SolvePnPMethod", "SOLVEPNP_MAX_COUNT"),
                             ("cv.OdometryFramePyramidType", "N_PYRAMIDS"),
                             ("cv.utils.logging.LogLevel", "ENUM_LOG_LEVEL_FORCE_INT"),
                             ("cv.flann.FlannIndexType", "LAST_VALUE_FLANN_INDEX_TYPE"),
                             ("cv.ColorConversionCodes", "COLOR_COLORCVT_MAX"),
                             ("cv.ConnectedComponentsTypes", "CC_STAT_MAX")]:
            info = self.all.enums[enum]
            self.assertNotIn(marker, info.by_constant)
            self.assertNotIn(marker, swift.enum(info))
            self.assertTrue(self.all.overrides.excluded(enum + "." + marker))

    def test_empty_octree_and_invalid_polygon_inputs(self):
        tree = self.all.classes["cv.Octree"]
        self.assertFalse(any(c.constructor for c in tree.functions))
        for name in ("createWithDepth", "createWithResolution"):
            factories = [c for c in tree.functions if c.name == name]
            self.assertEqual(len(factories), 1)
            self.assertIn("pointCloud", [p.name for p in factories[0].inputs])
        polygon = next(c for c in self.all.calls["geometry"] if c.name == "minEnclosingConvexPolygon")
        self.assertIn("checkVector(2, CV_32F)", cpp.function(polygon))
        self.assertIn("cv::checkRange", cpp.function(polygon))

    def test_corrected_parameters_do_not_modify_the_cached_header(self):
        comment = "@param flags Original description."
        corrected = docs.function(comment, [("flags", "flags")], [], None, "cv::first",
                                  corrections={"flags": "Corrected description."})
        self.assertIn("Corrected description.", "\n".join(corrected))
        other = docs.function(comment, [("flags", "flags")], [], None, "cv::second")
        self.assertIn("Original description.", "\n".join(other))

    def test_native_limitations_reach_swift_and_the_coverage_report(self):
        report = coverage.report(self.all, self.pin, HERE / "overrides")
        for module, name, phrase in [
            ("calib", "cv.calibrateMultiview", "ignores the supplied camera poses"),
            ("ptcloud", "cv.RgbdNormals.apply", "four-channel normals"),
            ("ptcloud", "cv.Octree.deletePoint", "leaves the old color in the voxel"),
            ("ptcloud", "cv.Octree.createWithDepth", "half as wide as the points need"),
            ("ptcloud", "cv.warpFrame", "an empty `warpedImage`"),
        ]:
            calls = [c for c in self.all.calls[module] if c.source.name == name]
            with self.subTest(name):
                self.assertTrue(calls)
                self.assertIn(phrase, report)
                for call in calls:
                    code = swift.functions(call)
                    self.assertEqual(code.count(phrase), len(list(call.forms())))
                    if name == "cv.RgbdNormals.apply":
                        self.assertNotIn("rows x cols x 3", code)
                    if name == "cv.calibrateMultiview":
                        self.assertNotIn("CALIB_USE_EXTRINSIC_GUESS are supported", code)
                        self.assertNotIn("CALIB_MODEL_PINHOLE or cv::CALIB_MODEL_PINHOLE", code)

    def test_scale_pointer_changes_the_affine_fit(self):
        calls = {c.name: c for c in self.all.calls["geometry"] if c.source.name == "cv.estimateAffine3D"}
        self.assertEqual(set(calls), {"estimateAffine3D", "estimateAffine3DWithScale", "estimateAffine3DWithoutScale"})
        self.assertIn("&value_scale", cpp.function(calls["estimateAffine3DWithScale"]))
        self.assertIn("nullptr, arg_force_rotation", cpp.function(calls["estimateAffine3DWithoutScale"]))
        self.assertEqual(calls["estimateAffine3DWithoutScale"].outputs, [])

    def test_initial_pose_selects_the_read_write_overload(self):
        for name in ("cv.solvePnP", "cv.solvePnPRansac", "cv.fisheye.solvePnP", "cv.fisheye.solvePnPRansac"):
            pair = [c for c in self.all.calls["geometry"] if c.source.name == name
                    and any(p.name == "useExtrinsicGuess" for p in c.params)]
            self.assertEqual(len(pair), 2)
            fresh, seeded = pair
            self.assertNotIn("useExtrinsicGuess", [p.name for p in fresh.inputs + seeded.inputs])
            self.assertEqual([p.name for p in fresh.outputs][:2], ["rvec", "tvec"])
            self.assertEqual([p.name for p in seeded.inputs if p.mode == "IO"], ["rvec", "tvec"])
            self.assertIn("rvec.withMutableHandle", swift.functions(seeded))
            self.assertIn("tvec.withMutableHandle", swift.functions(seeded))
            if name.endswith("Ransac"):
                for vector in ("rvec", "tvec"):
                    self.assertIn(f"{vector}.withZeroedHandle", swift.functions(fresh))
                    self.assertIn(f"arg_{vector}->m.release()", cpp.function(fresh))
                    self.assertNotIn(f"arg_{vector}->m.release()", cpp.function(seeded))
                    self.assertIn(f"if (!arg_{vector}->m.isContinuous())", cpp.function(seeded))
                self.assertIn("if (!returned)", cpp.function(fresh))
                self.assertIn("are empty", swift.functions(fresh))

    def test_generic_pose_guesses_have_independent_pixels(self):
        call = next(c for c in self.all.calls["geometry"] if c.name == "solvePnPGeneric")
        code = swift.functions(call)
        for guess in ("rvec", "tvec"):
            self.assertIn(f'{guess}.withArgumentHandle("solvePnPGeneric", keeping: .writing)', code)
        for points in ("objectPoints", "imagePoints", "cameraMatrix", "distCoeffs"):
            self.assertIn(f'{points}.withArgumentHandle("solvePnPGeneric", keeping: .no)', code)

    def test_check_arguments_before_native_indexing(self):
        for module, name, test in [
            ("calib", "cv.calibrateMultiview", "lcv::viewsFit(value_objPoints, value_imagePoints, value_detectionMask)"),
            ("calib", "cv.fisheye.stereoCalibrate", "lcv::viewsFit(value_objectPoints, value_imagePoints1)"),
            ("calib", "cv.fisheye.stereoCalibrate", "lcv::viewsFit(value_objectPoints, value_imagePoints2)"),
            ("ptcloud", "cv.Octree.KNNSearch", "arg_K > 0"),
            ("ptcloud", "cv.Octree.isPointInBound", "!lcv::ref<cv::Octree>(instance).empty()"),
            ("ptcloud", "cv.OdometryFrame.getPyramidAt", "arg_pyrType >= 0"),
            ("ptcloud", "cv.depthTo3dSparse", "lcv::sparseCoordinatesFit("),
            ("ptcloud", "cv.depthTo3d", "lcv::matOrEmpty(arg_mask).size()"),
            ("ptcloud", "cv.RgbdNormals.apply", "getRows()"),
            ("ptcloud", "cv.findPlanes", "arg_block_size > 0"),
            ("ptcloud", "cv.triangleRasterize", "cv::checkRange("),
            ("ptcloud", "cv.triangleRasterizeDepth", "cv::checkRange("),
            ("ptcloud", "cv.triangleRasterizeColor", "cv::checkRange("),
        ]:
            calls = [c for c in self.all.calls[module] if c.source.name == name]
            self.assertTrue(calls)
            for call in calls:
                body = cpp.function(call)
                self.assertIn(test, body)
                self.assertLess(body.index(test), body.index(call.source.simple_name + "(", body.index("lcv::guard")))

    def test_strided_camera_inputs_are_packed_only_when_necessary(self):
        for module, name, inputs in [
            ("calib", "cv.calibrateMultiview", ["detectionMask"]),
            ("geometry", "cv.minEnclosingConvexPolygon", ["points"]),
            ("ptcloud", "cv.Octree.createWithDepth", ["pointCloud", "colors"]),
            ("ptcloud", "cv.Octree.createWithResolution", ["pointCloud", "colors"]),
            ("ptcloud", "cv.triangleRasterize", ["vertices", "indices", "colors"]),
            ("ptcloud", "cv.triangleRasterizeColor", ["vertices", "indices", "colors"]),
            ("ptcloud", "cv.triangleRasterizeDepth", ["vertices", "indices"]),
        ]:
            calls = [c for c in self.all.calls[module] if c.source.name == name]
            self.assertEqual(len(calls), 2 if name == "cv.calibrateMultiview" else 1)
            for call in calls:
                body = cpp.function(call)
                for arg in inputs:
                    value = "value_" + arg
                    self.assertIn(f"if (!{value}.isContinuous()) {value} = {value}.clone();", body)
                    self.assertIn(value, body.split(name.replace(".", "::") + "(")[-1])
                    if module == "ptcloud":
                        self.assertIn(f"{value} = {value}.reshape(3, 1)", body)

    def test_only_the_color_volume_overload_has_an_image_to_check(self):
        calls = [c for c in self.all.calls["ptcloud"] if c.source.name == "cv.Volume.integrate"]
        self.assertEqual(len(calls), 3)
        for call in calls:
            has_image = any(p.name == "image" for p in call.inputs)
            self.assertEqual("lcv::volumeInputsFit(lcv::mat(arg_depth), lcv::mat(arg_image), instance->colored)"
                             in cpp.function(call), has_image)
            self.assertIn("lcv::mat(arg_pose).size()", cpp.function(call))

    def test_volume_defaults_follow_the_selected_storage_type(self):
        constructor = next(c for c in self.all.calls["ptcloud"] if c.source.name == "cv.Volume.Volume")
        # A dense volume's 128-cubed grid is unsuitable for each of the 8192 hash units.
        self.assertIn("VolumeSettings(lcv::in<cv::VolumeType>(arg_vtype))", cpp.function(constructor))
        self.assertIn("settings: VolumeSettings? = nil", swift.functions(constructor))

    def test_file_apis_report_a_disabled_opencv_filesystem(self):
        names = {"loadMesh", "saveMesh", "loadPointCloud", "savePointCloud", "loadGaussianSplats"}
        probed = {c.name for c in self.all.calls["ptcloud"] if "cv::utils::fs::exists" in cpp.function(c)}
        self.assertEqual(probed, names)
        self.assertIn("opencv2/core/utils/filesystem.hpp", cpp.bridge(self.all, "ptcloud"))

    def test_point_writers_validate_before_opening_and_check_the_result(self):
        for name in ("savePointCloud", "saveMesh"):
            call = next(c for c in self.all.calls["ptcloud"] if c.name == name)
            body = cpp.function(call)
            opening = body.index("lcv::PointCloudOutput value_filename")
            writing = body.index(f"cv::{name}(value_filename.path()")
            self.assertLess(body.index("pointAttributesFit"), opening)
            if name == "saveMesh":
                self.assertLess(body.index("meshFacesFit"), opening)
            self.assertLess(opening, writing)
            self.assertLess(writing, body.index("value_filename.commit("))

    def test_odometry_can_have_no_normals_computer(self):
        getter = next(c for c in self.all.calls["ptcloud"] if c.source.name == "cv.Odometry.getNormalsComputer")
        self.assertIn("-> RgbdNormals?", swift.functions(getter))
        self.assertIn(": nullptr", cpp.function(getter))
        factory = next(c for c in self.all.calls["ptcloud"] if c.source.name == "cv.RgbdNormals.create")
        self.assertNotIn("-> RgbdNormals?", swift.functions(factory))

    def test_normals_require_a_valid_camera_and_floating_point_depth(self):
        factory = next(c for c in self.all.calls["ptcloud"] if c.source.name == "cv.RgbdNormals.create")
        self.assertEqual([p.name for p in factory.inputs if p.default is None], ["rows", "cols", "depth", "K"])
        self.assertEqual(factory.inputs[2].swift_type, "Mat.Depth")
        self.assertEqual(factory.inputs[3].swift_type, "Mat")

    def test_geometry_modules_resolve_overloads(self):
        for module in ("calib", "geometry", "stereo", "ptcloud"):
            missing = [i.name for i in self.all.items if i.module == module and i.state == "missing"]
            self.assertEqual(missing, [], module)

    def test_rasterizer_settings_can_be_created_before_calling_the_setters(self):
        settings = self.all.classes["cv.TriangleRasterizeSettings"]
        constructors = [c for c in settings.functions if c.constructor]
        self.assertEqual(len(constructors), 1)
        self.assertIn("public convenience init()", swift.functions(constructors[0]))
        self.assertIn("cv::makePtr<cv::TriangleRasterizeSettings>()", cpp.function(constructors[0]))

    def test_no_markup_of_the_headers_is_left_in_the_documentation(self):
        macros = r"\\(?:fork\w*|vecthree\w*|cameramatrix|distcoeffs\w*|hdotsfor|mathbbm|bordermatrix|matTT)\b"
        for path, data in swift.files(self.all):
            comments = "\n".join(re.findall(r"^ *///(.*)$", data, re.M))
            self.assertEqual(re.findall(macros, comments), [], path)
            words = re.sub(r"```.*?```|`[^`]*`", "", comments, flags=re.S)
            self.assertEqual(re.findall(r".*(?:[@\\][a-zA-Z]|\[(?:in|out|in, ?out)\]|(?<!\w)%[A-Z]).*", words), [], path)

    def test_parameters_and_copied_texts_are_found(self):
        doc = """@brief Reads. @details Slowly.
            @param [out] image the frame \\f$\\vecthree{a}{b{c}}{d}\\f$
            @param[in,out] flag a switch. @see other \\n
            @returns a value"""
        self.assertEqual(docs.parameter_docs(doc).keys(), {"image", "flag"})
        text = "\n".join(docs.function(doc, [("flag", "flag")], [("image", "image")], None, "cv::read"))
        for part in ("Reads.", "Slowly.", "flag: a switch.",
                     r"- Returns: the frame `\begin{bmatrix} a\\ b{c}\\ d \end{bmatrix}`"):
            self.assertIn(part, text)
        self.assertNotIn("@", text)
        setter = next(f for f in self.parsed.functions if f.name == "cv.VariationalRefinement.setOmega")
        self.assertIn("Relaxation factor in SOR", docs.text(setter.doc)[0])

    def test_details_after_a_parameter_describe_the_function(self):
        doc = "@param [out] image Output pixels.\n@details Handles grayscale images."
        self.assertEqual(docs.parameter_docs(doc), {"image": "Output pixels."})
        self.assertEqual(docs.text(doc), ["Handles grayscale images."])

    def test_destination_documentation_matches_the_handle(self):
        zeroed = set()
        for calls in self.all.calls.values():
            for call in calls:
                if not call.mats:
                    continue
                methods = swift.functions(call).split("\n}\n")
                for method in methods:
                    if not re.search(r"\binto \w+: inout Mat", method):
                        continue
                    comment = method.partition("func ")[0]
                    for p in call.mats:
                        description = next((line for line in comment.splitlines()
                                            if f"- Parameter {p.swift}:" in line), "")
                        self.assertTrue(description, (call.c, p.swift))
                        if f"{p.swift}.withZeroedHandle" in method:
                            zeroed.add(call.c)
                            self.assertIn("replaced", description)
                            self.assertNotIn("reuse", description.lower())
        self.assertGreaterEqual(len(zeroed), 7)

    def test_initializers_of_a_base_class_are_not_inherited(self):
        files = "".join(data for path, data in swift.files(self.all) if "Classes" in path)
        declared = {m[0]: m[1] for m in re.findall(r"class (\w+): [\w. @]+\{\n(.*?)\n *}\n(?=\n|})", files, re.S)}
        for name in ("CharucoBoard", "GridBoard", "AffineBestOf2NearestMatcher", "BestOf2NearestRangeMatcher",
                     "TextDetectionModel", "TextDetectionModel_DB", "ClassificationModel"):
            self.assertIn("required init(adopting handle: OpaquePointer) { unsafe super.init", declared[name], name)
        for name in ("Board", "FeaturesMatcher", "Model"):
            self.assertIn("  init(notInherited handle: OpaquePointer)", declared[name], name)
        self.assertNotIn("init(", declared["ORB"].split("public")[0])

    def test_all_object_fields_have_accessors(self):
        for info in self.all.classes.values():
            for field in info.source.properties:
                names = {call.name for call in info.functions}
                stem = field.name[:1].upper() + field.name[1:]
                self.assertIn("get" + stem, names)
                self.assertEqual("set" + stem in names, field.writable)

    def test_overrides_without_effect_stop_generation(self):
        for table, key, value, message in (
                ("exclude", "cv.nothing.*", "a typo", "exclude: cv.nothing.*"),
                ("initial_guesses", "cv.solvePnPRansac", {"flag": "useExtrinsicGues", "outputs": ["rvec", "tvec"]},
                 "initial_guesses: cv.solvePnPRansac"),
                ("constants", "cv.NormTypes.NORM_NONE", "none", "constants: cv.NormTypes.NORM_NONE"),
                ("arguments", "cv.sort", {"flag": "SortFlags"}, "arguments: cv.sort: flag"),
                ("variants", "cv.inRange", [{"lower": "Scalar"}], "variants: cv.inRange: lower")):
            overrides = model.Overrides(HERE / "overrides")
            getattr(overrides, table)[key] = value
            with self.subTest(table), self.assertRaisesRegex(SystemExit, "no effect:\\n  " + re.escape(message)):
                model.Model(self.parsed, overrides, self.pin.modules)

    def test_a_table_that_a_merge_repeated_stops_generation(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "core.json").write_text('{"checks": {"cv.a": ["b"]}, "checks": {}}')
            with self.assertRaisesRegex(SystemExit, r"core\.json has \['checks'\] twice"):
                model.Overrides(Path(folder))

    def test_unknown_nested_override_entries_stop_generation(self):
        for table, key, member, value in (
                ("arguments", "cv.dnn.Layer", "preferableTarge", "Target"),
                ("mat_inputs", "cv.ANNIndex.knnSearch(Mat query, Mat indices, Mat dists, int knn, int search_k)",
                 "knn", "borrow"),  # real argument, but not a matrix input
                ("field_defaults", "cv.detail.CameraParams", "focla", "1"),
                ("defaults", "cv.calcHist", "hist", "noArray()"),  # an output
                ("mat_layouts", "cv.calibrateMultiview", "detctionMask", "contiguous"),
                ("api_notes", "cv.RgbdNormals.apply", "paramters", {}),
                ("initial_guesses", "cv.Feature2D.detectAndCompute", "outpus", ["keypoints"]),
                ("values", "Point", "feilds", []),
                ("parameter_names", "cv.ORB.create", "WAT_K", "wtaK")):
            overrides = model.Overrides(HERE / "overrides")
            getattr(overrides, table)[key][member] = value
            with self.subTest(table), self.assertRaisesRegex(SystemExit, re.escape(member)):
                model.Model(self.parsed, overrides, self.pin.modules)

    def test_unmatched_list_entries_and_check_operands_stop_generation(self):
        for table, key, value, typo in (
                ("checks", "cv.add", "lcv::mat(arg_srrc).empty()", "arg_srrc"),
                ("checks", "cv.add", "value_src1.empty()", "value_src1"),  # no converted value in the Mat overload
                ("checks", "cv.calcHist", "value_histSizes.size() < 3", "value_histSizes"),
                ("prefixes", "cv.DataLayout", "DNN_LAYUOT_", "DNN_LAYUOT_"),
                ("variants", "cv.inRange", {"$typo": "Scalar"}, "$typo"),
                ("inputs", "cv.AffineFeature.getViewParams", "tilts", "tilts")):
            overrides = model.Overrides(HERE / "overrides")
            getattr(overrides, table).setdefault(key, []).append(value)
            with self.subTest(table, value=value), self.assertRaisesRegex(SystemExit, re.escape(typo)):
                model.Model(self.parsed, overrides, self.pin.modules)

    def test_invalid_nested_values_do_not_change_the_api_silently(self):
        for table, key, member, typo in (
                ("modes", "cv.normalize", "dst", "OUT"),
                ("initial_guesses", "cv.Feature2D.detectAndCompute", "empty_on_failure", "yes"),
                ("arguments", "cv.calcOpticalFlowPyrLK", "flags", "OpticalFloFlags"),
                ("defaults", "cv.calcHist", "mask", "noArry()"),
                ("initial_guesses", "cv.solvePnPRansac", "empty_on_failure", "yes"),
                ("initial_guesses", "cv.Feature2D.detectAndCompute", "flag", "useProvidedKeypoint"),
                ("values", "Point", "style", "memberwize"),
                ("values", "Point", "fields", [["x", "int", "itn"]]),
                ("values", "Scalar", "shape", [-4])):
            overrides = model.Overrides(HERE / "overrides")
            getattr(overrides, table)[key][member] = typo
            with self.subTest(table, member=member), self.assertRaisesRegex(SystemExit, re.escape(str(typo))):
                model.Model(self.parsed, overrides, self.pin.modules)

    def test_state_runs_in_order_and_only_on_the_selected_overload(self):
        overrides = model.Overrides(HERE / "overrides")
        key = "cv.dnn.TextRecognitionModel.recognize(frame)"
        overrides.state[key] = {"let": ["const int limit = instance->vocPruneSize;"],
                                "before": ["instance->vocPruneSize = 0;"],
                                "after": ["instance->vocPruneSize = limit;"]}
        overrides.checks[key] = ["limit >= 0"]
        plan = model.Model(self.parsed, overrides, self.pin.modules)
        single, regions = [cpp.function(c) for c in plan.calls["dnn"] if c.name == "recognize"]
        statements = ["const int limit", "CV_Assert(limit >= 0)", "vocPruneSize = 0", ".recognize(",
                      "vocPruneSize = limit", "results.commit()"]
        indices = [single.index(s) for s in statements]
        self.assertEqual(indices, sorted(indices))
        self.assertNotIn("const int limit", regions)

    def test_invalid_state_stops_generation(self):
        method = "cv.dnn.TextRecognitionModel.recognize"
        for key, entry, error in (
                ("cv.unknown", {"after": ["return;"]}, "cv.unknown"),
                (method, {"aftr": ["return;"]}, "aftr"),
                (method, {"let": []}, "let"),
                (method, {"before": "return;"}, "before"),
                (method, {"before": ["instance->vocPrunSize = 1;"]}, "vocPrunSize"),
                (method, {"before": ["(*instance).vocPrunSize = 1;"]}, "vocPrunSize"),
                (method, {"after": ["instance->vocPruneSize = arg_wrong;"]}, "arg_wrong"),
                (method, {"let": ["auto count = value_roiRects.size();"]}, "value_roiRects"),
                ("cv.Tracker.init", {"after": ["instance->vocPruneSize = 1;"]}, "vocPruneSize"),
                ("cv.Tracker.update", {"before": ["instance->initialized = returned;"]}, "returned"),
                ("cv.Tracker.init", {"after": ["instance->initialized = returned;"]}, "returned"),
                ("cv.ANNIndex.create", {"after": ["out_result->dimm = arg_dim;"]}, "dimm"),
                ("cv.ANNIndex.create", {"before": ["out_result->dimension = arg_dim;"]}, "out_result")):
            overrides = model.Overrides(HERE / "overrides")
            overrides.state[key] = entry
            with self.subTest(key, entry=entry), self.assertRaisesRegex(SystemExit, re.escape(error)):
                model.Model(self.parsed, overrides, self.pin.modules)

    def test_vocabulary_limits_are_checked_only_when_decoding(self):
        setter, = [c for c in self.all.calls["dnn"] if c.name == "setDecodeOptsCTCPrefixBeamSearch"]
        emitted = cpp.function(setter)
        self.assertNotIn("getVocabulary", emitted)
        self.assertLess(emitted.index(".setDecodeOpts"), emitted.index("instance->vocPruneSize = arg_vocPruneSize"))
        recognize = [cpp.function(c) for c in self.all.calls["dnn"] if c.name == "recognize"]
        self.assertEqual(len(recognize), 2)
        for body in recognize:
            self.assertLess(body.index("getVocabulary().size() + 1"), body.index(".recognize("))
            self.assertIn("CTC-prefix-beam-search", body)

    def test_initial_pose_selects_the_read_write_overload(self):
        for name in ("cv.solvePnP", "cv.solvePnPRansac", "cv.fisheye.solvePnP", "cv.fisheye.solvePnPRansac"):
            pair = [c for c in self.all.calls["geometry"] if c.source.name == name
                    and any(p.name == "useExtrinsicGuess" for p in c.params)]
            self.assertEqual(len(pair), 2)
            fresh, seeded = pair
            self.assertNotIn("useExtrinsicGuess", [p.name for p in fresh.inputs + seeded.inputs])
            self.assertEqual([p.name for p in fresh.outputs][:2], ["rvec", "tvec"])
            self.assertEqual([p.name for p in seeded.inputs if p.mode == "IO"], ["rvec", "tvec"])
            self.assertIn("rvec.withMutableHandle", swift.functions(seeded))
            self.assertIn("tvec.withMutableHandle", swift.functions(seeded))
            if name.endswith("Ransac"):
                for vector in ("rvec", "tvec"):
                    self.assertIn(f"{vector}.withZeroedHandle", swift.functions(fresh))
                    self.assertIn(f"arg_{vector}->m.release()", cpp.function(fresh))
                    self.assertNotIn(f"arg_{vector}->m.release()", cpp.function(seeded))
                    self.assertIn(f"if (!arg_{vector}->m.isContinuous())", cpp.function(seeded))
                self.assertIn("if (!returned)", cpp.function(fresh))
                self.assertIn("are empty", swift.functions(fresh))

    def test_generic_pose_guesses_have_independent_pixels(self):
        call = next(c for c in self.all.calls["geometry"] if c.name == "solvePnPGeneric")
        code = swift.functions(call)
        for guess in ("rvec", "tvec"):
            self.assertIn(f'{guess}.withArgumentHandle("solvePnPGeneric", keeping: .writing)', code)
        for points in ("objectPoints", "imagePoints", "cameraMatrix", "distCoeffs"):
            self.assertIn(f'{points}.withArgumentHandle("solvePnPGeneric", keeping: .no)', code)

    def test_strided_pose_inputs_and_failed_usac_pose(self):
        for name in ("cv.solvePnP", "cv.solvePnPGeneric", "cv.fisheye.solvePnP", "cv.fisheye.solvePnPRansac"):
            for call in [c for c in self.all.calls["geometry"] if c.source.name == name]:
                for arg in ("objectPoints", "imagePoints"):
                    self.assertIn(f"if (!value_{arg}.isContinuous())", cpp.function(call))
        usac, = [c for c in self.all.calls["geometry"] if c.name == "solvePnPRansac"
                 and any(p.name == "params" for p in c.params)]
        for arg in ("rvec", "tvec"):
            self.assertIn(f"arg_{arg}->m.release()", cpp.function(usac))

    def test_geometry_and_stereo_preconditions(self):
        usac = [c for c in self.all.calls["geometry"] if any(p.type and p.type.swift == "UsacParams" for p in c.params)]
        self.assertEqual(len(usac), 5)
        for call in usac:
            body = cpp.function(call)
            self.assertIn("lcv::samplerFits(value_params)", body)
            self.assertEqual("needsNeighbors" in body, call.name == "findEssentialMat")
        for module, name, test in (("geometry", "cv.minEnclosingConvexPolygon", "polygonFits(value_points, arg_k)"),
                                   ("geometry", "cv.buildMST", "e.source < 0 || e.target < 0"),
                                   ("stereo", "cv.stereoRectifyUncalibrated", "arg_F).size() == cv::Size(3, 3)"),
                                   ("stereo", "cv.stereoRectify", "lcv::cameraFits(lcv::mat(arg_cameraMatrix2))")):
            call, = [c for c in self.all.calls[module] if c.source.name == name]
            self.assertIn(test, cpp.function(call))
        polygon, = [c for c in self.all.calls["geometry"] if c.name == "minEnclosingConvexPolygon"]
        self.assertIn("minEnclosingTriangle", swift.functions(polygon))

    def test_depth_and_octree_guards(self):
        calls = self.all.calls["ptcloud"]
        for name in ("createWithDepth", "createWithResolution"):
            factory, = [c for c in calls if c.source.name == "cv.Octree." + name]
            self.assertIn("pointCloud", [p.name for p in factory.inputs])
            self.assertIn("out_result->points", cpp.function(factory))
        for name, check in (("registerDepth", "value_outputImagePlaneSize.width"),
                            ("depthTo3dSparse", "sparseCoordinatesFit"), ("findPlanes", "arg_block_size > 0"),
                            ("deletePoint", "equal < instance->points"), ("KNNSearch", "arg_K > 0")):
            call, = [c for c in calls if c.name == name]
            self.assertIn(check, cpp.function(call))
        for name, element in (("IterCounts", "Int"), ("MinGradientMagnitudes", "Float")):
            getter, = [c for c in calls if c.name == "get" + name]
            setter, = [c for c in calls if c.name == "set" + name]
            self.assertEqual(getter.outputs[0].type.swift, f"[{element}]")
            self.assertEqual(setter.inputs[0].type.swift, f"[{element}]")
        for c in [c for c in calls if c.source.name == "cv.Volume.integrate"]:
            self.assertIn("cv::Size(4, 4)", cpp.function(c))
            if any(p.name == "frame" for p in c.inputs):
                self.assertIn("lcv::volumeInputsFit(lcv::ref<cv::OdometryFrame>(arg_frame), instance->colored)", cpp.function(c))
            else:
                self.assertIn("lcv::mat(arg_depth)", cpp.function(c))

    def test_png_encoder_checks_memory_and_file_paths(self):
        names = {"imwritemulti": "value_img", "imencodemulti": "value_imgs",
                 "imwriteanimation": "value_animation.frames", "imencodeanimation": "value_animation.frames"}
        for name, argument in names.items():
            call, = [c for c in self.all.calls["imgcodecs"] if c.name == name]
            body = cpp.function(call)
            self.assertIn(f", {argument}))", body)
            self.assertLess(body.index("lcv::framesFit("), body.index(f"cv::{name}("))

    def test_photo_types_and_exposure_times_are_documented_and_checked(self):
        calls = self.all.calls["photo"]
        for name in ("colorChange", "illuminationChange", "textureFlattening", "seamlessClone", "pencilSketch", "stylization"):
            call, = [c for c in calls if c.name == name]
            self.assertIn("CV_8UC3", cpp.function(call))
            self.assertEqual(swift.functions(call).count("three 8-bit channels"), len(list(call.forms())))
        for owner in ("CalibrateCRF", "MergeExposures", "MergeDebevec", "MergeRobertson"):
            call, = [c for c in calls if c.source.name == f"cv.{owner}.process"]
            self.assertIn("lcv::validExposures(value_src, lcv::mat(arg_times))", cpp.function(call))
            self.assertIn("exposure time", swift.functions(call))
        for name in ("cv.AlignExposures.process", "cv.AlignMTB.process", "cv.AlignMTB.calculateShift"):
            call, = [c for c in calls if c.source.name == name]
            self.assertIn("lcv::validAlignment(", cpp.function(call))

    def test_stitching_requires_a_transform_and_prepared_buffers(self):
        calls = self.all.calls["stitching"]
        create, = [c for c in calls if c.source.name == "cv.PyRotationWarper.PyRotationWarper"]
        self.assertEqual([p.name for p in create.inputs], ["type", "scale"])
        for name, part, count in (("cv.Stitcher.estimateTransform", "instance->hasSeams = instance->hasTransform", 1),
                                  ("cv.Stitcher.stitch", "instance->hasTransform = returned", 2),
                                  ("cv.Stitcher.composePanorama", "instance->hasSeams = false", 2),
                                  ("cv.detail.Blender.prepare", "instance->prepared = ", 2),
                                  ("cv.detail.Blender.feed", "instance->prepared", 1),
                                  ("cv.detail.Blender.blend", "instance->prepared = {}", 1),
                                  ("cv.detail.ExposureCompensator.apply", "compensates(", 1),
                                  ("cv.detail.waveCorrect", "cv::Size(3, 3)", 1),
                                  ("cv.detail.matchesGraphAsString", "value_paths.size() * value_paths.size()", 1)):
            methods = [cpp.function(c) for c in calls if c.source.name == name]
            self.assertEqual(len(methods), count, name)
            for body in methods:
                self.assertIn(part, body)

    def test_video_guards_cover_each_overload(self):
        for name, check, count in (("cv.Tracker.init", "trackable(", 1), ("cv.Tracker.update", "instance->initialized", 1),
                                   ("cv.BackgroundSubtractor.apply", "|| instance->modelSize ==", 2),
                                   ("cv.BackgroundSubtractor.apply", "lcv::modelFits(", 2),
                                   ("cv.BackgroundSubtractor.getBackgroundImage", "instance->modelSize", 1),
                                   ("cv.DenseOpticalFlow.collectGarbage", "cv::DISOpticalFlow", 1),
                                   ("cv.findTransformECCMultiScale", "value_eccParams.nlevels > 0", 1)):
            calls = [c for c in self.all.calls["video"] if c.source.name == name]
            self.assertEqual(len(calls), count, name)
            for call in calls:
                self.assertIn(check, cpp.function(call), name)
        tracker = next(c for c in self.all.calls["video"] if c.source.name == "cv.Tracker.init")
        self.assertIn("box.intersection(", swift.functions(tracker))

    def test_bad_documentation_fields_stop_generation(self):
        for note, typo in (({"text": "Test", "paramters": {}}, "paramters"),
                           ({"text": "Test", "parameters": {"bbx": "Bad label"}}, "bbx")):
            overrides = model.Overrides(HERE / "overrides")
            overrides.api_notes["cv.Tracker.init"] = note
            with self.subTest(note), self.assertRaisesRegex(SystemExit, typo):
                model.Model(self.parsed, overrides, self.pin.modules)

    def test_check_guidance_reaches_all_swift_overloads_and_the_report(self):
        report = coverage.report(self.all, self.pin, HERE / "overrides")
        for module, name, phrase in (
                ("video", "cv.Tracker.init", "box.intersection("),
                ("geometry", "cv.minEnclosingConvexPolygon", "minEnclosingTriangle"),
                ("ptcloud", "cv.registerDepth", "at least as wide and as tall"),
                ("features", "cv.ANNIndex.load", "same layout"),
                ("flann", "cv.flann.Index.load", "20-bit"),
                ("stitching", "cv.Stitcher.composePanorama", "replacement images")):
            calls = [c for c in self.all.calls[module] if c.source.name == name]
            with self.subTest(name):
                self.assertTrue(calls)
                self.assertIn(phrase, report)
                for call in calls:
                    self.assertEqual(swift.functions(call).count(phrase), len(list(call.forms())))

    def test_saved_index_and_matcher_checks(self):
        matcher = [c for c in self.all.calls["features"] if c.source.owner == "cv.DescriptorMatcher"
                   and c.name in ("train", "match", "knnMatch", "radiusMatch")]
        self.assertEqual(len(matcher), 7)
        for call in matcher:
            body = cpp.function(call)
            self.assertIn("::ready(", body)
            self.assertEqual("masksFit(" in body, call.name == "radiusMatch")
        for module, name, check in (("features", "cv.ANNIndex.load", "annoyFits("),
                                    ("features", "cv.ANNIndex.create", "out_result->metric = arg_distType"),
                                    ("flann", "cv.flann.Index.load", "searchable(")):
            call, = [c for c in self.all.calls[module] if c.source.name == name]
            self.assertIn(check, cpp.function(call))

    def test_feature_and_marker_inputs_are_checked_in_all_forms(self):
        compute = [c for c in self.all.calls["features"] if c.source.name in
                   ("cv.Feature2D.compute", "cv.Feature2D.detectAndCompute")]
        self.assertEqual(len(compute), 4)
        for call in compute:
            body = cpp.function(call)
            self.assertIn("lcv::normalizeSiftAngles(", body)
            self.assertLess(body.index("lcv::normalizeSiftAngles("), body.index("lcv::ref<cv::Feature2D>"))
        distances = [c for c in self.all.calls["objdetect"] if c.name == "getDistanceToId"]
        self.assertEqual(len(distances), 2)
        for call in distances:
            self.assertIn("cv::Size(self.markerSize, self.markerSize)", cpp.function(call))
        crop, = [c for c in self.all.calls["objdetect"] if c.name == "alignCrop"]
        self.assertIn("lcv::mat(arg_face_box).cols >= 14", cpp.function(crop))

    def test_a_struct_default_that_the_headers_do_not_give_stops_generation(self):
        overrides = model.Overrides(HERE / "overrides")
        del overrides.field_defaults["cv.detail.CameraParams"]
        plan = model.Model(self.parsed, overrides, self.pin.modules)
        with self.assertRaisesRegex(SystemExit, "no default for cv.detail.CameraParams.focal"):
            swift.value(plan.values["cv.detail.CameraParams"])
        self.assertIn("focal: Double = 1, aspect: Double = 1, ppx: Double = 0",
                      swift.value(self.all.values["cv.detail.CameraParams"]))
        self.assertIn("source: Int, target: Int, weight: Double)", swift.value(self.all.values["cv.MSTEdge"]))

    def test_binding_test_helpers_are_not_public(self):
        for path, data in swift.files(self.all):
            self.assertIsNone(re.search(r"public [\w ]*(FunctionParams|OriginalClassName|enum nested|func dumpI)", data), path)
            for block in re.findall(r"^extension CV\.utils(?:\.nested[\w.]*)? \{\n.*?^\}", data, re.M | re.S):
                if "FunctionParams" in block or "nested" in block.split("{")[0]:
                    self.assertNotIn("public ", block, path)

    def test_an_unreviewed_object_input_stops_generation(self):
        overrides = model.Overrides(HERE / "overrides")
        key = next(k for k in overrides.mat_inputs if k.startswith("cv.DescriptorMatcher.add("))
        del overrides.mat_inputs[key]
        with self.assertRaisesRegex(SystemExit, "DescriptorMatcher.add.*descriptors"):
            model.Model(self.parsed, overrides, self.pin.modules)

    def test_an_unreviewed_reference_stops_generation(self):
        for table, name, argument in (("modes", "cv.AffineFeature.getViewParams", "tilts"),
                                      ("inputs", "cv.mcc.CCheckerDetector.draw", "checkers")):
            overrides = model.Overrides(HERE / "overrides")
            del getattr(overrides, table)[name]
            with self.subTest(name), self.assertRaisesRegex(SystemExit, f"{name} takes {argument} as a non-const"):
                model.Model(self.parsed, overrides, self.pin.modules)

    def test_non_const_references_are_found_by_their_spelling(self):
        writable = {(f.name, a.name) for f in self.parsed.functions for a in f.arguments if a.writable}
        self.assertIn(("cv.detail.overlapRoi", "roi"), writable)
        calls = {c.source.name: c for c in self.all.calls["stitching"]}
        for name, results in (("mapForward", ["u", "v"]), ("mapBackward", ["x", "y"])):
            self.assertEqual([p.name for p in calls["cv.detail.SphericalProjector." + name].outputs], results)
        for name in ("cv.GaussianBlur", "cv.drawMatches"):
            self.assertFalse([a for f, a in writable if f == name])

    def test_outputs_that_keep_content_are_passed_as_they_are(self):
        # A new function with a mask, a border or an accumulate flag needs a look at its implementation.
        overwritten = {"cv.colorChange", "cv.depthTo3d", "cv.detail.createWeightMap",
                       "cv.goodFeaturesToTrack", "cv.illuminationChange",
                       "cv.matchTemplate", "cv.recoverPose", "cv.seamlessClone", "cv.textureFlattening",
                       "cv.warpFrame"}
        for calls in self.all.calls.values():
            for call in calls:
                names = {p.name for p in call.inputs}
                if not call.mats or not names & {"mask", "borderMode", "border_mode", "accumulate", "update"}:
                    continue
                with self.subTest(call.source.name):
                    self.assertTrue([p for p in call.mats if p.unwritten] or call.source.name in overwritten)

    def test_unwritten_camera_outputs_are_zero_in_every_overload(self):
        for module, name, output in (
            ("geometry", "cv.findFundamentalMat", "mask"),
            ("geometry", "cv.findEssentialMat", "mask"),
            ("geometry", "cv.estimateAffine3D", "inliers"),
            ("geometry", "cv.estimateTranslation3D", "inliers"),
            ("geometry", "cv.solvePnPRansac", "inliers"),
            ("geometry", "cv.fisheye.solvePnPRansac", "inliers"),
            ("geometry", "cv.projectPoints", "jacobian"),
            ("geometry", "cv.fisheye.projectPoints", "jacobian"),
            ("stereo", "cv.StereoMatcher.compute", "disparity"),
            ("ptcloud", "cv.RgbdNormals.apply", "normals"),
            ("imgproc", "cv.initInverseRectificationMap", "map2"),
        ):
            with self.subTest(name):
                calls = [c for c in self.all.calls[module] if c.source.name == name
                         and any(p.name == output for p in c.mats)]
                self.assertTrue(calls)
                for call in calls:
                    self.assertIn(f"{output}.withZeroedHandle", swift.functions(call))

    def test_only_the_speckle_workspace_needs_zeroed_allocations(self):
        call = next(c for c in self.all.calls["stereo"] if c.name == "filterSpeckles")
        code = swift.functions(call)
        self.assertIn("buf.withUpdatedHandle", code)
        self.assertIn("img.withMutableHandle", code)

    def test_partly_written_outputs_must_be_matrices(self):
        for table, name, argument in (("updates", "cv.copyTo", "src"), ("zeroed", "cv.solveCubic", "coeffs")):
            overrides = model.Overrides(HERE / "overrides")
            getattr(overrides, table)[name] = [argument]
            with self.subTest(name), self.assertRaisesRegex(SystemExit, f"{table} lists {argument}"):
                model.Model(self.parsed, overrides, self.pin.modules)

    def test_packing_cannot_discard_writes_to_an_output(self):
        overrides = model.Overrides(HERE / "overrides")
        overrides.mat_layouts["cv.minEnclosingConvexPolygon"] = {"polygon": "contiguous"}
        with self.assertRaisesRegex(SystemExit, "invalid input matrix layout"):
            model.Model(self.parsed, overrides, self.pin.modules)

    def test_ownership_decisions_match_the_exact_input_lists(self):
        decisions = {}
        for calls in self.all.calls.values():
            for call in calls:
                if call.accessor:
                    continue
                args = {p.name: p.ownership for p in call.inputs if p.ownership}
                if args:
                    decisions[model._signature(call.source, typed=True)] = args
        self.assertEqual(self.all.overrides.mat_inputs, decisions)

    def test_object_inputs_use_the_shared_matrix_helpers(self):
        def function(module, name, accessor=""):
            return swift.functions(next(c for c in self.all.calls[module]
                                        if c.source.name == name and c.accessor == accessor))

        # FaceRecognizerSF normalizes its nominal inputs in place.
        match = function("objdetect", "cv.FaceRecognizerSF.match")
        self.assertIn('faceFeature1.withArgumentHandle("FaceRecognizerSF.match", keeping: .writing)', match)
        self.assertIn('faceFeature2.withArgumentHandle("FaceRecognizerSF.match", keeping: .writing)', match)
        self.assertIn('inputs.withArgumentHandles("dnn.Layer.finalize", keeping: .writing)',
                      function("dnn", "cv.dnn.Layer.finalize"))
        self.assertIn('descriptors.withArgumentHandles("DescriptorMatcher.add", keeping: .reading)',
                      function("features", "cv.DescriptorMatcher.add"))
        self.assertIn('src.withArgumentHandle("CLAHE.apply", keeping: .no)', function("imgproc", "cv.CLAHE.apply"))
        self.assertIn('value.withArgumentHandle("KalmanFilter.statePost", keeping: .writing)',
                      function("video", "cv.KalmanFilter.statePost", "set"))
        maps = function("imgproc", "cv.convertMaps")
        self.assertEqual(maps.count(".withOutputHandle"), 2)
        self.assertNotIn(".withMutableHandle", maps)

    def test_exposure_alignment_returns_the_matrices_it_fills(self):
        expected = {"cv.AlignExposures.process": ["dst"], "cv.AlignMTB.process": ["dst"]}
        actual = {c.source.name: [p.name for p in c.outputs]
                  for c in self.all.calls["photo"] if c.source.name in expected}
        self.assertEqual(actual, expected)

    def test_scored_circles_use_the_vector_overload(self):
        # The Python convenience wrapper takes &circles_acc.front() even for no detections.
        call = next(c for c in self.api.calls["imgproc"] if c.name == "HoughCirclesWithAccumulator")
        self.assertIn("cv::HoughCircles(", cpp.function(call))
        self.assertIn("std::vector<cv::Vec4f>", cpp.function(call))
        self.assertIn("method: HoughModes", swift.functions(call))

    def test_labels_and_fields_use_lower_camel_case(self):
        for name, expected in {"try_use_gpu": "tryUseGpu", "f0_ok": "f0Ok", "version_ABI": "versionABI", "Func": "func",
                               "R_cam2gripper": "rCam2gripper", "L2gradient": "l2gradient", "K": "K", "P1": "P1",
                               "size_2_3": "size2_3", "ksize": "ksize", "_3dImage": "_3dImage"}.items():
            self.assertEqual(naming.parameter(name), expected)
        pattern = re.compile(r"_|[a-z][A-Za-z0-9]*|[A-Z][0-9]*|_3dImage|size[0-9_]*")
        for calls in self.all.calls.values():
            for call in calls:
                names = [p.swift for p in call.params if p.fixed is None]
                self.assertEqual(len(names), len(set(names)), call.source.name)
                labels = [label for form in call.forms() for label, _, _ in form] + names
                self.assertEqual([n for n in labels if not pattern.fullmatch(n)], [], call.source.name)
        for info in self.all.values.values():
            self.assertEqual([f.name for f in info.fields if not pattern.fullmatch(f.name)], [], info.name)

    def test_only_reviewed_masks_can_be_omitted(self):
        optional = {"cv.copyTo", "cv.calcHist", "cv.thresholdWithMask", "cv.goodFeaturesToTrack",
                    "cv.Feature2D.detectAndCompute", "cv.warpFrame", "cv.seamlessClone", "cv.colorChange",
                    "cv.illuminationChange", "cv.textureFlattening", "cv.findTransformECC", "cv.findTransformECCWithMask"}
        required = {"cv.inpaint", "cv.detail.Blender.feed", "cv.detail.createWeightMap", "cv.calibrateMultiview"}
        seen = set()
        for calls in self.all.calls.values():
            for call in calls:
                name = call.source.name
                if name in optional | required:
                    for p in call.inputs:
                        if p.type.is_mat and p.name.lower().endswith("mask"):
                            seen.add(name)
                            with self.subTest(call.c, argument=p.name):
                                self.assertEqual(p.swift_type, "Mat?" if name in optional else "Mat")
                                self.assertEqual(p.default, "nil" if name in optional else None)
                                if name in optional:
                                    self.assertIn(f"lcv::matOrEmpty(arg_{p.name})", cpp.function(call))
        self.assertEqual(seen, optional | required)

    def test_irregular_labels_and_unnamed_arguments(self):
        labels = {(c.source.name, p.name): p.swift for calls in self.all.calls.values()
                  for c in calls for p in c.params if p.fixed is None}
        for name, argument, expected in (
                ("cv.ORB.create", "WTA_K", "wtaK"), ("cv.solvePnPRefineVVS", "VVSlambda", "vvsLambda"),
                ("cv.detail.ExposureCompensator.getMatGains", "arg1", "gains"),
                ("cv.detail.ExposureCompensator.setMatGains", "arg1", "gains"),
                ("cv.PyRotationWarper.setScale", "arg1", "scale"),
                ("cv.calcOpticalFlowFarneback", "winsize", "winSize"),
                ("cv.dnn.blobFromImage", "scalefactor", "scalefactor"),
                ("cv.batchDistance", "crosscheck", "crosscheck")):
            with self.subTest(name):
                self.assertEqual(labels[name, argument], expected)
        self.assertFalse([k for k, v in labels.items() if re.fullmatch(r"arg\d+", v)])
        inherited = next(i for i in self.all.items if i.name.startswith("cv.detail.NoExposureCompensator.apply("))
        self.assertEqual(inherited.reason, "inherited from cv.detail.ExposureCompensator")

    def test_detect_and_compute_uses_only_keypoints_the_caller_supplied(self):
        calls = [c for c in self.all.calls["features"] if c.source.name == "cv.Feature2D.detectAndCompute"]
        self.assertEqual(len(calls), 2)
        detected, supplied = calls
        self.assertEqual([p.name for p in detected.outputs], ["keypoints", "descriptors"])
        self.assertEqual([p.name for p in supplied.outputs], ["descriptors"])
        for call, flag in ((detected, "false"), (supplied, "true")):
            self.assertNotIn("useProvidedKeypoints", swift.functions(call))
            self.assertIn(f"value_keypoints, arg_descriptors->m, {flag})", cpp.function(call))
        self.assertIn("keypoints: inout [KeyPoint]", swift.functions(supplied))
        self.assertIn("lcv::in<std::vector<cv::KeyPoint>>(*arg_keypoints)", cpp.function(supplied))

    def test_codes_have_the_type_that_the_documentation_names(self):
        types = {(call.source.name, p.name): p.type.swift
                 for calls in self.all.calls.values() for call in calls for p in call.params if p.type}
        backend, target = "CV.dnn.Backend", "CV.dnn.Target"
        expected = {("cv.warpPolar", "flags"): "InterpolationFlags", ("cv.demosaicing", "code"): "ColorConversionCodes",
                    ("cv.SIFT.create", "descriptorType"): "Mat.Depth", ("cv.ORB.create", "WTA_K"): "Int",
                    ("cv.dnn.Net.getFLOPS", "netInputTypes"): "[MatType]",
                    ("cv.dnn.Net.setPreferableBackend", "backendId"): backend,
                    ("cv.dnn.Net.setPreferableTarget", "targetId"): target}
        for name in ("FaceDetectorYN", "FaceRecognizerSF"):
            expected |= {(f"cv.{name}.create", "backend_id"): backend, (f"cv.{name}.create", "target_id"): target}
        for name in ("DISK", "XFeat"):
            expected |= {(f"cv.{name}.create", "backendId"): backend, (f"cv.{name}.create", "targetId"): target}
        expected |= {("cv.LightGlueMatcher.create", "backend"): backend, ("cv.LightGlueMatcher.create", "target"): target}
        self.assertEqual({key: types.get(key) for key in expected}, expected)

    def test_an_int_whose_documentation_names_an_enum_stops_generation(self):
        overrides = model.Overrides(HERE / "overrides")
        del overrides.arguments["cv.ORB.create"]
        with self.assertRaisesRegex(SystemExit, r"cv\.ORB\.create takes WTA_K as int.*NormTypes"):
            model.Model(self.parsed, overrides, self.pin.modules)

    def test_types_in_capitals_become_words(self):
        names = {info.swift for info in self.all.enums.values()}
        self.assertLessEqual({"CV.dnn.NaryEltwiseLayer.Operation", "CV.detail.TrackerSamplerCSC.Mode", "LDR"}, names)
        self.assertEqual([n for n in names if "." in n and n.rsplit(".", 1)[1].isupper()], [])

    def test_digits_of_neighbouring_words_stay_apart(self):
        names = naming.constant_names(["DICT_4X4_50", "DICT_4X4_100", "DICT_ARUCO_ORIGINAL"], ["DICT_"])
        self.assertEqual(list(names.values()), ["dict4x4_50", "dict4x4_100", "arucoOriginal"])
        names = naming.constant_names(["COLOR_SPACE_XYZ_D65_2", "COLOR_SPACE_XYZ_D65_10", "COLOR_SPACE_REC_709_RGB"],
                                      ["COLOR_SPACE_"])
        self.assertEqual(list(names.values()), ["xyzD65_2", "xyzD65_10", "rec709Rgb"])


class CommandTests(unittest.TestCase):
    def setUp(self):
        root = source.ROOT / "local"
        root.mkdir(exist_ok=True, mode=0o700)
        scratch = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def run_generator(self, *args, seed="1"):
        return subprocess.run([sys.executable, str(HERE / "generate.py"), "--output", str(self.scratch), *args],
                              cwd=self.scratch, env=dict(os.environ, PYTHONHASHSEED=seed),
                              text=True, capture_output=True)

    def test_deterministic_check_rejects_stale_missing_and_orphaned_files(self):
        self.assertEqual(self.run_generator().returncode, 0)
        first = {p: p.read_bytes() for p in self.scratch.rglob("*") if p.is_file()}
        self.assertGreater(len(first), 10)
        self.assertEqual(self.run_generator(seed="25").returncode, 0)
        self.assertEqual(first, {p: p.read_bytes() for p in self.scratch.rglob("*") if p.is_file()})
        self.assertEqual(self.run_generator("--check", seed="934").returncode, 0)
        stale = self.scratch / generate.SWIFT / "Runtime.swift"
        stale.write_text("// stale")
        missing = self.scratch / generate.C / "include/Generated/lcv_generated.h"
        missing.unlink()
        orphan = stale.with_name("Orphan.swift")
        orphan.write_text(generate.MARK + "\n")
        result = self.run_generator("--check")
        self.assertEqual(result.returncode, 1)
        for path in (stale, missing, orphan):
            self.assertIn(path.name, result.stderr)
        self.assertEqual(stale.read_text(), "// stale")
        self.assertFalse(missing.exists())
        self.assertTrue(orphan.exists())
        self.assertEqual(self.run_generator().returncode, 0)
        self.assertFalse(orphan.exists())
        self.assertEqual(self.run_generator("--check").returncode, 0)

    def test_checks_the_commit_before_loading_a_parser(self):
        pin = source.Pin()
        pin.commit = "0" * 40
        with self.assertRaisesRegex(SystemExit, "opencv.conf pins"):
            source.find_source(pin)

    def test_untracked_headers_do_not_enter_the_pin(self):
        # A tiny repository gives this test a controlled dirty tree without editing OpenCV.
        repo = self.scratch / "source"
        repo.mkdir()

        def git(*args):
            return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

        git("init", "--quiet")
        header = repo / "modules/test/include/test.hpp"
        header.parent.mkdir(parents=True)
        header.write_text("// tracked\n")
        git("add", "modules")
        git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "Fixture")
        pin = source.Pin()
        pin.commit = git("rev-parse", "HEAD")
        self.assertEqual(source.find_source(pin, repo), repo)
        header.with_name("extra.hpp").write_text("// untracked\n")
        with self.assertRaisesRegex(SystemExit, "local changes"):
            source.find_source(pin, repo)


if __name__ == "__main__":
    unittest.main()
