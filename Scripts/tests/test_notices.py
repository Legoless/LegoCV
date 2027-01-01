"""Run with python3 Scripts/tests/test_notices.py on either build host."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
COLLECTOR = ROOT / "Scripts/opencv-notices.py"


class NoticeTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "local").mkdir(mode=0o700, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "local")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "COPYRIGHT").write_text("Copyright (C) 2026 OpenCV Foundation\n")

    def collect(self, unit):
        (self.root / "sources").write_text(unit + "\n")
        return subprocess.run([sys.executable, COLLECTOR, "--source", ".", "--sources", "sources",
                               "--output", "notices"], cwd=self.root, capture_output=True, text=True)

    def test_header_named_by_macro(self):
        (self.root / "font.cc").write_text('#define TABLE "table.hh"\n#include TABLE\n')
        (self.root / "table.hh").write_text("// Copyright Table Authors\n")
        result = self.collect("font.cc")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Copyright Table Authors", (self.root / "notices").read_text())

    def test_missing_jpeg_simd_terms(self):
        names = ("jsimdext.inc", "jdct.inc", "jcolsamp.inc")
        (self.root / "codec.asm").write_text("".join(f'%include "{name}"\n' for name in names))
        for name in names:
            (self.root / name).write_text(f"; {name} - common declarations\n; Copyright SIMD Authors\n")
        self.assertEqual(self.collect("codec.asm").returncode, 0)
        notices = (self.root / "notices").read_text()
        for name in names:
            path = self.root / name
            text = path.read_text()
            self.assertIn(name, notices)
            for missing in ("file", "notice"):
                with self.subTest(name=name, missing=missing):
                    if missing == "file":
                        path.unlink()
                    else:
                        path.write_text("; No attribution\n")
                    result = self.collect("codec.asm")
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(name, result.stderr)
            path.write_text(text)


if __name__ == "__main__":
    unittest.main()
