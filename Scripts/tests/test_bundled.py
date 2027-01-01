"""Verify symbol ownership and the final archive check with real object files."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
APPLE = sys.platform == "darwin"
TOOLS = ["xcrun"] if APPLE else []


class BundledTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "local").mkdir(mode=0o700, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="link check ", dir=ROOT / "local")
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        (self.work / "deps").mkdir()
        (self.work / "3rdparty").mkdir()
        self.tool = os.environ.get("LLVM_OBJCOPY", str(ROOT / "Scripts/apple/llvm-objcopy.sh") if APPLE else "llvm-objcopy")
        self.compile("vendor.o", """
            #include <utility>
            struct Berry { int n; };
            auto swap_berry = &std::swap<Berry>;
            auto swap_int = &std::swap<int>;
            namespace orchard { int peel() { return 1; } }
            namespace cv { int keep() { return 2; } }
            extern "C" int __attribute__((weak)) future_codec() { return 3; }
        """)
        self.compile("3rdparty/direct.o", "int direct_data __attribute__((common));", "c")
        self.compile("caller.o", """
            extern "C" int future_codec();
            extern "C" const char* zlibVersion();
            extern "C" int direct_data;
            namespace orchard { int header_only() { return 4; } }
            namespace grove { int from_header() { return 5; } }
            namespace cv { int client() { return future_codec() + direct_data + *zlibVersion(); } }
        """)
        for archive, members in [("deps/vendor.a", ["vendor.o"]), ("combined.a", ["vendor.o", "3rdparty/direct.o", "caller.o"])]:
            subprocess.run(TOOLS + ["ar", "rcs", archive, *members], cwd=self.work, check=True)
        (self.work / "compile_commands.json").write_text(json.dumps([
            {"directory": str(self.work), "command": "clang -c direct.c -o 3rdparty/direct.o"},
            {"directory": str(self.work), "command": "clang -I/source/3rdparty/grove/include", "output": "caller.o"}
        ]))

    def compile(self, name, source, language="c++"):
        subprocess.run(TOOLS + ["clang", "-x", language, "-c", "-", "-o", name], cwd=self.work,
                       input=source, text=True, check=True)

    def rewrite(self, *args):
        return subprocess.run([sys.executable, "-B", ROOT / "Scripts/opencv-symbols.py", "combined.a", ".", "deps", *args],
                              env=dict(os.environ, LLVM_OBJCOPY=self.tool), cwd=self.work, text=True, capture_output=True)

    def test_definitions_and_calls(self):
        self.assertIn("Unrenamed bundled symbol", self.rewrite("--check").stderr)
        result = self.rewrite()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.rewrite("--check").returncode, 0)
        nm = subprocess.check_output(TOOLS + ["llvm-nm", "-g", "-j", "combined.a"], cwd=self.work, text=True)
        for fragment in ("future_codec", "direct_data", "orchard", "grove", "5Berry"):
            matches = [line for line in nm.splitlines() if fragment in line]
            self.assertTrue(matches, fragment)
            self.assertTrue(all("legocv_" in line for line in matches), matches)
        self.assertIn("_zlibVersion" if APPLE else "zlibVersion", nm.splitlines())
        demangled = subprocess.check_output(TOOLS + ["llvm-nm", "-g", "-j", "-C", "combined.a"],
                                            cwd=self.work, text=True)
        self.assertIn("cv::keep()", demangled)
        self.assertIn("cv::client()", demangled)
        self.assertRegex(demangled, r"::swap(?:\[abi:\w+\])?<int>")

    def test_incomplete_rewrite_keeps_original(self):
        # Simulate a tool that succeeds without changing any symbol.
        tool = self.work / "noop"
        tool.write_text('#!/bin/sh\ncp "$2" "$3"\n')
        tool.chmod(0o700)
        self.tool = str(tool)
        original = (self.work / "combined.a").read_bytes()
        result = self.rewrite()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unrenamed bundled symbol", result.stderr)
        self.assertEqual((self.work / "combined.a").read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
