"""Swift coverage maps the opening brace of each generated declaration."""

import contextlib
import io
from pathlib import Path
import runpy
import tempfile
import unittest

report = runpy.run_path(str(Path(__file__).resolve().parents[2] / "untested.py"))["report"]


class CoverageTests(unittest.TestCase):
    def test_overloads_and_initializers_are_counted_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "VideoioClasses1.swift"
            path.write_text("""  public convenience init() { self.init(handle) }
  public func `open`(
    _ path: String
  ) throws(OpenCVError) {
    try withHandle { value in }
  }
  public func `open`(_ index: Int) throws(OpenCVError) { }
  func lower() { }
""")
            counts = {(path, 1): 2, (path, 4): 0, (path, 5): 0, (path, 7): 1}
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                report("videoio", counts, path.parent)
            self.assertEqual(err.getvalue(), "videoio: 1 untested of 3\n")
            self.assertEqual(out.getvalue(),
                             "VideoioClasses1.swift:2: public func `open`( _ path: String ) throws(OpenCVError)\n")
            with self.assertRaisesRegex(SystemExit, "No coverage record"):
                report("videoio", {}, path.parent)

    def test_returning_and_reusing_an_output_have_separate_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "GeometryFunctions1.swift"
            into = "public static func project(_ points: Mat, into dst: inout Mat) throws(OpenCVError)"
            path.write_text("  public static func project(_ points: Mat) throws(OpenCVError) -> Mat { points }\n"
                            f"  {into} {{ dst = points }}\n")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                report("geometry", {(path, 1): 1, (path, 2): 0}, path.parent)
            self.assertEqual(err.getvalue(), "geometry: 1 untested of 2\n")
            self.assertEqual(out.getvalue(), f"{path.name}:2: {into}\n")
