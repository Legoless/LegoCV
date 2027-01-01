"""The diagnostic package observes the same calls without changing the shipped bindings."""

import contextlib
import io
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from lcvgen import cpp, headers, model, source
import check_inputs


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

    def test_short_rows_are_packed_only_for_borrowed_inputs(self):
        body = self.checked("imgproc_accumulate")
        for arg in ("src", "mask"):
            self.assertIn(f"lcv::packShortRows(arg_{arg})", body)
        self.assertNotIn("packShortRows(arg_dst)", body)
        self.assertNotIn("packShortRows", self.checked("core_randn"))
        self.assertNotIn("packShortRows", self.checked("imgproc_LineSegmentDetector_detect"))
        self.assertNotIn("packShortRows(arg_mask)", self.checked("photo_seamlessClone"))
        for suffix in ("Image", "Images", "ImageWithParams", "ImagesWithParams"):
            self.assertNotIn("packShortRows", self.checked("dnn_dnn_blobFrom" + suffix))
        bounds = self.checked("core_inRange_2")
        self.assertLess(bounds.index("packShortRows(arg_lowerb)"), bounds.index("lcv::boundFits("))
        self.assertNotIn("packShortRows(arg_lowerb)", self.checked("core_inRange"))

    def test_short_rows_inside_arrays_and_values(self):
        self.assertIn("packShortRows(value_mv)", self.checked("core_merge"))
        nested = self.checked("calib_calibrateMultiview")
        self.assertIn("for (auto &element0 : value_imagePoints)", nested)
        self.assertIn("packShortRows(element0)", nested)
        self.assertIn("packShortRows(value_animation.still_image)", self.checked("imgcodecs_imencodeanimation"))
        self.assertNotIn("packShortRows(value_dictionary", self.checked("objdetect_aruco_GridBoard_new"))
        self.assertNotIn("packShortRows(value_dictionary", self.checked("objdetect_aruco_ArucoDetector_new"))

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
                                       ("cv.find4QuadCornerSubpix", "corners", "byte_row"),
                                       ("cv.GaussianBlur", "sigmaX", "contiguous"), ("cv.LUT", "lut", "typo")]:
            choices = model.Overrides(HERE / "overrides")
            choices.mat_layouts[name] = {argument: layout}
            with self.assertRaisesRegex(SystemExit, "invalid input matrix layout"):
                model.Model(self.parsed, choices, self.modules)

    def test_only_opted_in_inout_arguments_are_packed(self):
        choices = model.Overrides(HERE / "overrides")
        choices.mat_layouts["cv.find4QuadCornerSubpix"] = {"corners": "contiguous"}
        api = model.Model(self.parsed, choices, self.modules)
        calls = {call.c: cpp.function(call) for call in api.calls["objdetect"]}
        body = calls["lcv_objdetect_find4QuadCornerSubpix"]
        self.assertLess(body.index("lcv::packMutable(arg_corners)"), body.index("cv::find4QuadCornerSubpix("))
        self.assertIn("arg_corners->m", body)
        self.assertNotIn("packMutable", calls["lcv_objdetect_drawChessboardCorners"])

    def test_inventory_excludes_only_internal_and_uninstrumented_calls(self):
        from lcvgen.input_checks import inventory
        names = set(inventory(self.api))
        expected = {c.c for c in self.calls.values()
                    if not c.internal and "InputChecks audit(" in cpp.function(c, input_checks=True)}
        self.assertEqual(names, expected)
        self.assertIn("lcv_core_split", names)
        self.assertIn("lcv_core_merge", names)


class TraceTests(unittest.TestCase):
    def results(self, *runs):
        # The same public operation is called several times by different tests.
        lines = ["◇ Suite PixelTests started."]
        records = bytearray()
        serial = 0
        for test, values in runs:
            lines.append(f"◇ Test {test}() started.")
            for byte in values:
                lines.append(f"LCV-CALL {serial} lcv_core_split")
                records.extend(f"{serial} mv 2 0 1 2 2\n".encode() + bytes([byte, 0]))
                serial += 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results"
            path.write_bytes(records)
            return check_inputs.matrices(path, check_inputs.trace(lines))

    def test_call_order_matters_but_test_order_does_not(self):
        a = ("planes", [0x35, 0xa5])
        b = ("second", [0x19])
        data = self.results(a, b)
        self.assertEqual(data, self.results(b, a))
        for changed in ([0xa5, 0x35], [0x35], [0x35, 0xa5, 0x35]):
            other = self.results(("planes", changed), b)
            self.assertIn("lcv_core_split.mv", check_inputs.differences(data, other))

    def test_unasserted_split_plane_in_padded_run_is_compared(self):
        packed = self.results(("loop", [7] * 100))
        padded = self.results(("loop", [11] * 100))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertTrue(check_inputs.compare(packed, packed, padded))
            self.assertFalse(check_inputs.compare(packed, packed, packed))
        self.assertIn("output differs with padded inputs: lcv_core_split.mv", output.getvalue())

    def test_truncated_output_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results"
            for data in (b"", b"0 dst 0 0 1 2 2\n\x35"):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    check_inputs.matrices(path, {0: ("test", "f", 0)})

    def test_interrupt_removes_late_build_records(self):
        # Emulate SwiftPM finishing its last build record after the driver exits.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scripts = root / "Scripts"
            (scripts / "generate").mkdir(parents=True)
            for name in ("Sources", "Tests", "Artifacts"):
                (root / name).mkdir()
            (root / "Package.swift").touch()
            command = scripts / "check-inputs.sh"
            shutil.copy(HERE.parent / command.name, command)
            shutil.copy(HERE / "check_inputs.py", scripts / "generate")
            generate = scripts / "generate/generate.py"
            generate.write_text("#!/bin/sh\nexit 0\n")
            generate.chmod(0o700)
            swift = root / "swift"
            swift.write_text("""#!/usr/bin/env python3
from pathlib import Path
import signal, subprocess, sys, time
path = Path.cwd()
def finish(*_):
    code = "import time, pathlib, sys; time.sleep(.10); pathlib.Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)"
    subprocess.Popen([sys.executable, "-c", code, str(path / ".build" / "records")])
    sys.exit(0)
signal.signal(signal.SIGINT, finish)
(path / "started").touch()
time.sleep(10)
""")
            swift.chmod(0o700)
            work = root / "checks with spaces"
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"], LCV_CHECK_DIR=str(work))
            with subprocess.Popen([command], cwd=root, env=env, start_new_session=True,
                                  stderr=subprocess.PIPE) as runner:
                deadline = time.monotonic() + 10
                while not list(work.glob("*/started")) and runner.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(list(work.glob("*/started")))
                os.killpg(runner.pid, signal.SIGINT)
                runner.communicate(timeout=10)
                self.assertEqual(runner.returncode, 130)
            time.sleep(.25)
            self.assertEqual(list(work.iterdir()), [])
