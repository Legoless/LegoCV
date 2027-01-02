"""Decisions about core and imgproc that the parsed signatures alone cannot verify."""

from collections import Counter
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from lcvgen import cpp, headers, model, source, swift


class CoreAndImgprocTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = source.Pin()
        src = source.find_source(pin)
        cls.headers = headers.Headers(source.load_header_parser(src), src, pin, pin.modules, source.module_headers)
        cls.api = model.Model(cls.headers, model.Overrides(HERE / "overrides"), pin.modules)

    def test_only_reviewed_headers_contribute_exclusions(self):
        # Catch new declarations hidden by a wildcard when the OpenCV pin changes.
        declarations = self.headers.classes + self.headers.functions + self.headers.enums
        files = {d.name: d.header for d in declarations if d.module == "core"}
        omitted = [i for i in self.api.items if i.module == "core" and i.state == "excluded"]
        by_header = Counter(files[i.name.partition("(")[0].strip()] for i in omitted)
        self.assertEqual(by_header, {
            "opencv2/core/cuda.hpp": 183, "opencv2/core/opengl.hpp": 10,
            "opencv2/core/bindings_utils.hpp": 44, "opencv2/core/mat.hpp": 11,
            "opencv2/core/ocl.hpp": 3, "opencv2/core/utils/instrumentation.hpp": 3,
            "opencv2/core/quaternion.hpp": 2, "opencv2/core.hpp": 2, "opencv2/core/check.hpp": 1,
        })
        reasons = {i.name: i.reason for i in omitted}
        self.assertIn("ParamType", reasons["cv.Param"])
        self.assertIn("UMat::getMat", reasons["cv.AccessFlag"])
        self.assertIn("CheckContext", reasons["cv.detail.TestOp"])
        self.assertEqual([i.name for i in self.api.items if i.module == "imgproc" and i.state != "available"], [])

    def test_points_flow_into_shape_operations_and_corner_refinement(self):
        def forms(module, name, *names):
            return {tuple(p.type.swift for p in call.inputs if p.name in names)
                    for call in self.api.calls[module] if call.source.name == "cv." + name}

        for name, argument in (("contourArea", "contour"), ("arcLength", "curve"), ("boundingRect", "array")):
            self.assertEqual(forms("geometry", name, argument), {("Mat",), ("[Point]",), ("[Point2f]",)})
        self.assertEqual(forms("geometry", "matchShapes", "contour1", "contour2"),
                         {("Mat", "Mat"), ("[Point]", "[Point]"), ("[Point2f]", "[Point2f]")})
        self.assertEqual(forms("geometry", "convexityDefects", "contour"), {("Mat",), ("[Point]",)})
        self.assertEqual(forms("imgproc", "cornerSubPix", "corners"), {("Mat",), ("[Point2f]",)})
        for call in self.api.calls["imgproc"]:
            if call.source.name == "cv.cornerSubPix":
                self.assertEqual([p.name for p in call.inputs if p.mode == "IO"], ["corners"])

    def test_threshold_documents_both_dry_run_results(self):
        call = next(c for c in self.api.calls["imgproc"] if c.source.name == "cv.threshold")
        generated = swift.functions(call)
        self.assertIn("With `.dryrun`, the returned `dst` is empty.", generated)
        self.assertIn("With `.dryrun`, `dst` stays unchanged.", generated)
        self.assertNotIn("outside a mask", generated)

    def test_broadcast_checks_both_shape_forms_before_calling_opencv(self):
        calls = [c for c in self.api.calls["core"] if c.source.name == "cv.broadcast"]
        self.assertEqual(len(calls), 2)
        for call in calls:
            shape = next(p for p in call.inputs if p.name == "shape")
            body = cpp.function(call)
            self.assertIn("lcv::validBroadcastShape(", body)
            self.assertLess(body.index("lcv::validBroadcastShape("), body.index("cv::broadcast("))
            if shape.type.is_mat:
                self.assertEqual(shape.ownership, "clone")
                self.assertIn('shape.withArgumentHandle("broadcast", keeping: .writing)', swift.functions(call))
            else:
                self.assertIn("cv::Mat(value_shape)", body)

    def test_all_writable_storage_arguments_check_the_destination(self):
        checked = Counter()
        for calls in self.api.calls.values():
            for call in calls:
                for arg in call.source.arguments:
                    if arg.type == "FileStorage" and arg.writable:
                        checked[call.source.name] += 1
                        with self.subTest(call.c):
                            self.assertIn(f"arg_{arg.name}->object->isOpened() && arg_{arg.name}->writing",
                                          cpp.function(call))
        self.assertEqual(checked["cv.Algorithm.write"], 2)
        self.assertIn("cv.Feature2D.write", checked)
        self.assertIn("cv.DescriptorMatcher.write", checked)
        self.assertGreaterEqual(sum(checked.values()), 9)

    def test_file_node_documentation_distinguishes_names_and_values(self):
        descriptions = {c.source.name: swift.functions(c) for c in self.api.calls["core"] if c.name != "at"}
        for owner in ("cv.FileNode", "cv.FileStorage"):
            self.assertIn("missing key", descriptions[owner + ".operator[]"])
        self.assertIn("empty string", descriptions["cv.FileNode.name"])
        for name in ("cv.FileNode.real", "cv.FileNode.string", "cv.FileStorage.root"):
            self.assertIn("Throws `OpenCVError`", descriptions[name])
