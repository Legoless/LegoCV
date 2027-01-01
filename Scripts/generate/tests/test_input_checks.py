"""The diagnostic package observes the same calls without changing the shipped bindings."""

from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from lcvgen import cpp, headers, model, source
from check_inputs import differences, matrices


class InputChecksTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = source.Pin()
        src = source.find_source(pin)
        parsed = headers.Headers(source.load_header_parser(src), src, pin, pin.modules, source.module_headers)
        cls.parsed, cls.modules = parsed, pin.modules
        cls.api = model.Model(parsed, model.Overrides(HERE / "overrides"), pin.modules)
        cls.calls = {c.c: c for calls in cls.api.calls.values() for c in calls}

    def checked(self, name):
        call = self.calls["lcv_" + name]
        self.assertNotIn("audit.", cpp.function(call))
        return cpp.function(call, input_checks=True)

    def test_only_read_only_arguments_are_watched(self):
        body = self.checked("imgproc_accumulate")
        self.assertIn('audit.input("src", arg_src)', body)
        self.assertIn('audit.input("mask", arg_mask)', body)
        self.assertNotIn('audit.input("dst"', body)
        self.assertIn('audit.output("dst", arg_dst)', body)
        self.assertLess(body.index('audit.input('), body.index('cv::accumulate('))
        self.assertLess(body.index('cv::accumulate('), body.index('audit.output('))

    def test_matrices_inside_vectors_and_values_are_checked(self):
        self.assertIn('audit.input("mv"', self.checked("core_merge"))
        self.assertIn('audit.output("mv"', self.checked("core_split"))
        self.assertIn('audit.input("animation.frames"', self.checked("imgcodecs_imencodeanimation"))
        self.assertIn('audit.output("animation.stillImage"', self.checked("imgcodecs_imdecodeanimation"))
        nested = self.checked("calib_calibrateMultiview")
        self.assertIn("audit.each<lcv_array>", nested)
        self.assertIn('audit.input("imagePoints"', nested)

    def test_direct_and_shared_results(self):
        self.assertIn('audit.output("result", result)', self.checked("imgcodecs_imread"))
        self.assertNotIn('audit.input("dst"', self.checked("core_copyTo"))
        self.assertIn('audit.output("dst"', self.checked("core_copyTo"))

    def test_normal_files_contain_no_instrumentation(self):
        for path, contents in cpp.files(self.api):
            self.assertNotIn("InputChecks", contents, path)
            self.assertNotIn("audit.", contents, path)

    def test_only_matrix_variants_are_packed(self):
        choices = model.Overrides(HERE / "overrides")
        choices.mat_layouts.update({"cv.inRange": {"lowerb": "contiguous", "upperb": "contiguous"},
                                    "cv.merge": {"mv": "contiguous"}})
        api = model.Model(self.parsed, choices, self.modules)
        calls = {call.c: cpp.function(call) for call in api.calls["core"]}
        self.assertNotIn("isContinuous()", calls["lcv_core_inRange"])
        for arg in ("lowerb", "upperb"):
            self.assertIn(f"if (!value_{arg}.isContinuous()) value_{arg} = value_{arg}.clone();",
                          calls["lcv_core_inRange_2"])
        self.assertIn("for (auto &image : value_mv)", calls["lcv_core_merge"])
        self.assertIn("if (!image.isContinuous()) image = image.clone();", calls["lcv_core_merge"])

    def test_packed_rows_for_byte_and_point_columns(self):
        body = self.checked("imgcodecs_imdecodeanimation")
        self.assertIn("value_buf = value_buf.reshape(1, 1)", body)
        self.assertNotIn("reshape(", self.checked("imgcodecs_imdecodeanimation_2"))
        choices = model.Overrides(HERE / "overrides")
        choices.mat_layouts["cv.Octree.createWithResolution"] = {"pointCloud": "triples"}
        api = model.Model(self.parsed, choices, self.modules)
        calls = [c for c in api.calls["ptcloud"] if c.source.name == "cv.Octree.createWithResolution"]
        self.assertTrue(any("value_pointCloud.reshape(3, 1)" in cpp.function(c) for c in calls))

    def test_layouts_reject_wrong_directions_types_and_unknown_rules(self):
        for name, argument, layout in [("cv.merge", "dst", "contiguous"), ("cv.merge", "mv", "triples"),
                                       ("cv.GaussianBlur", "sigmaX", "contiguous"), ("cv.LUT", "lut", "typo")]:
            choices = model.Overrides(HERE / "overrides")
            choices.mat_layouts[name] = {argument: layout}
            with self.assertRaisesRegex(SystemExit, "invalid input matrix layout"):
                model.Model(self.parsed, choices, self.modules)

    def test_output_comparison_preserves_every_byte_and_occurrence(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results"

            def read(data):
                path.write_bytes(data)
                return matrices(path)

            a = b"f dst 0 0 1 2 2\n\x35\x00"
            b = b"f dst 0 0 1 2 2\n\xa5\x00"
            self.assertFalse(differences(read(a + b), read(b + a)))
            for other in (a, a + a, (a + b).replace(b"1 2", b"2 1"), (a + b).replace(b"dst 0", b"dst 1")):
                self.assertEqual(differences(read(a + b), read(other)), {"f.dst"})
            with self.assertRaises(ValueError):
                read(b[:-1])
            with self.assertRaises(ValueError):
                read(b"")
