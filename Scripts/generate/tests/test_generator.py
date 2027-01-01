"""Generator invariants, using the same pinned source as a real generation."""

from collections import Counter
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import generate
from lcvgen import cpp, headers, model, naming, source, swift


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
            self.assertEqual(expected, actual, module)
        for api in (self.api, self.all):
            for item in api.items:
                self.assertIn(item.state, ("available", "excluded", "missing"))
                if item.state != "available":
                    self.assertTrue(item.reason, item.name)
        self.assertEqual([i.name for i in self.api.items if i.state == "missing"], [])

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
        for path, data in generate.generate(self.all, self.pin, self.src).items():
            self.assertNotIn(str(source.ROOT), data, path)
            self.assertIsNone(re.search(r"[\w.+-]+@[\w.-]+\.\w+", data), path)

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
                             ("cv.OdometryFramePyramidType", "N_PYRAMIDS")]:
            info = self.all.enums[enum]
            self.assertNotIn(marker, info.by_constant)
            self.assertNotIn(marker, swift.enum(info))
            self.assertTrue(self.all.overrides.excluded(enum + "." + marker))

    def test_empty_octree_and_invalid_polygon_inputs(self):
        tree = self.all.classes["cv.Octree"]
        self.assertFalse(any(c.constructor for c in tree.functions))
        polygon = next(c for c in self.all.calls["geometry"] if c.name == "minEnclosingConvexPolygon")
        self.assertIn("checkVector(2, CV_32F)", cpp.function(polygon))
        self.assertIn("cv::checkRange", cpp.function(polygon))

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

    def test_check_arguments_before_native_indexing(self):
        for module, name, test in [
            ("calib", "cv.calibrateMultiview", "camera.size() == value_objPoints.size()"),
            ("calib", "cv.fisheye.stereoCalibrate", "value_imagePoints1.size() == value_imagePoints2.size()"),
            ("ptcloud", "cv.Octree.KNNSearch", "arg_K > 0"),
            ("ptcloud", "cv.Octree.isPointInBound", "!lcv::ref<cv::Octree>(instance).empty()"),
            ("ptcloud", "cv.OdometryFrame.getPyramidAt", "arg_pyrType >= 0"),
            ("ptcloud", "cv.depthTo3dSparse", "cv::checkRange("),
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

    def test_only_the_color_volume_overload_has_an_image_to_check(self):
        calls = [c for c in self.all.calls["ptcloud"] if c.source.name == "cv.Volume.integrate"]
        self.assertEqual(len(calls), 3)
        for call in calls:
            has_image = any(p.name == "image" for p in call.inputs)
            self.assertEqual("lcv::mat(arg_image).size()" in cpp.function(call), has_image)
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

    def test_all_object_fields_have_accessors(self):
        for info in self.all.classes.values():
            for field in info.source.properties:
                names = {call.name for call in info.functions}
                stem = field.name[:1].upper() + field.name[1:]
                self.assertIn("get" + stem, names)
                self.assertEqual("set" + stem in names, field.writable)

    def test_an_unreviewed_object_input_stops_generation(self):
        overrides = model.Overrides(HERE / "overrides")
        key = next(k for k in overrides.mat_inputs if k.startswith("cv.DescriptorMatcher.add("))
        del overrides.mat_inputs[key]
        with self.assertRaisesRegex(SystemExit, "DescriptorMatcher.add.*descriptors"):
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
        self.assertIn('face_feature1.withArgumentHandle("FaceRecognizerSF.match", keeping: .writing)', match)
        self.assertIn('face_feature2.withArgumentHandle("FaceRecognizerSF.match", keeping: .writing)', match)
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
        for call in self.all.calls["photo"]:
            if call.source.name in ("cv.AlignExposures.process", "cv.AlignMTB.process"):
                self.assertEqual([p.name for p in call.outputs], ["dst"])

    def test_scored_circles_use_the_vector_overload(self):
        # The Python convenience wrapper takes &circles_acc.front() even for no detections.
        call = next(c for c in self.api.calls["imgproc"] if c.name == "HoughCirclesWithAccumulator")
        self.assertIn("cv::HoughCircles(", cpp.function(call))
        self.assertIn("std::vector<cv::Vec4f>", cpp.function(call))
        self.assertIn("method: HoughModes", swift.functions(call))

    def test_digits_of_neighbouring_words_stay_apart(self):
        names = naming.constant_names(["DICT_4X4_50", "DICT_4X4_100", "DICT_ARUCO_ORIGINAL"])
        self.assertEqual(list(names.values()), ["dict4x4_50", "dict4x4_100", "arucoOriginal"])
        names = naming.constant_names(["COLOR_SPACE_XYZ_D65_2", "COLOR_SPACE_XYZ_D65_10", "COLOR_SPACE_REC_709_RGB"])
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
