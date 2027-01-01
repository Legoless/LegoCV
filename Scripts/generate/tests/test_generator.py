"""Generator invariants, using the same pinned source as a real generation."""

from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from lcvgen import cpp, headers, model, source, swift


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = source.Pin()
        src = source.find_source(pin)
        parsed = headers.Headers(source.load_header_parser(src), src, pin, pin.modules, source.module_headers)
        cls.all = model.Model(parsed, model.Overrides(HERE / "overrides"), pin.modules)
        cls.api = model.Model(parsed, model.Overrides(HERE / "overrides"), ["core", "imgproc"])

    def test_all_object_fields_have_accessors(self):
        for info in self.all.classes.values():
            for field in info.source.properties:
                names = {call.name for call in info.functions}
                stem = field.name[:1].upper() + field.name[1:]
                self.assertIn("get" + stem, names)
                self.assertEqual("set" + stem in names, field.writable)

    def test_scored_circles_use_the_vector_overload(self):
        # The Python convenience wrapper takes &circles_acc.front() even for no detections.
        call = next(c for c in self.api.calls["imgproc"] if c.name == "HoughCirclesWithAccumulator")
        self.assertIn("cv::HoughCircles(", cpp.function(call))
        self.assertIn("std::vector<cv::Vec4f>", cpp.function(call))
        self.assertIn("method: HoughModes", swift.functions(call))


if __name__ == "__main__":
    unittest.main()
