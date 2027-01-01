"""Run with python3 Scripts/tests/test_notices.py on either build host."""

import ast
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
        (self.root / "codec.asm").write_text('%include "jsimdext.inc"\n')
        result = self.collect("codec.asm")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("libjpeg-turbo SIMD", result.stderr)
        (self.root / "jsimdext.inc").write_text("; jsimdext.inc - common declarations\n; Copyright SIMD Authors\n")
        self.assertEqual(self.collect("codec.asm").returncode, 0)
        self.assertIn("Copyright SIMD Authors", (self.root / "notices").read_text())

    def test_scope_is_documented(self):
        self.assertIn("generated", ast.get_docstring(ast.parse(COLLECTOR.read_text())))


if __name__ == "__main__":
    unittest.main()
