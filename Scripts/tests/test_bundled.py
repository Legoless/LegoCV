"""Verify symbol ownership and the final archive check with real object files."""

import os
from pathlib import Path
import shlex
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
        (self.work / "fruit").mkdir()
        (self.work / "fruit/api.h").write_text("""
            namespace orchard { int header_only() { return 4; } }
            namespace grove { int from_header() { return 5; } }
        """)
        self.tool = os.environ.get("LLVM_OBJCOPY", str(ROOT / "Scripts/apple/llvm-objcopy.sh") if APPLE else "llvm-objcopy")
        self.compile("vendor.o", """
            #include <utility>
            struct Berry { int n; };
            auto swap_berry = &std::swap<Berry>;
            auto swap_int = &std::swap<int>;
            namespace orchard { int peel() { return 1; } }
            namespace cv { struct Value { int n; }; int keep() { return 2; } }
            namespace cvflann { int public_api() { return 3; } }
            auto swap_cv = &std::swap<cv::Value>;
            extern "C" int opencv_dnn_mlas_max_threads() { return 1; }
            int cvRound(double x) { return int(x); }
            extern "C" int __attribute__((weak)) future_codec() { return 3; }
        """)
        self.compile("unknown.o", "int direct_data __attribute__((common)); int novel_codec(void) { return 23; }", "c")
        self.compile("caller.o", """
            #include "fruit/api.h"
            #include <typeinfo>
            #include <utility>
            extern "C" int future_codec();
            extern "C" const char* zlibVersion();
            extern "C" int direct_data;
            namespace harvest {
                int next() { return 6; }
                thread_local int counter = next();
                int read() { return counter; }
                __attribute__((weak, noinline)) int weight() { return 7; }
            }
            // "name" is also part of the demangler's "typeinfo name for" annotation.
            struct name { int n; };
            using Pair = std::pair<int, name>;
            const auto& private_info = typeid(Pair);
            const auto& standard_info = typeid(std::pair<int, int>);
            void pair_swap(Pair& a, Pair& b) { a.swap(b); }
            namespace cv {
                int next() { return 1; }
                thread_local int marker = next();
                int read() { return marker; }
                int from_library() { return harvest::weight(); }
                int (*provider())() { return &harvest::weight; }
            }
            namespace cv {
                int imported();
                int client() { return future_codec() + direct_data + *zlibVersion() + imported(); }
            }
        """)
        self.compile("importer.o", "namespace cv { int imported() { return 5; } }")
        self.archive("rcs", "vendor.o", "caller.o", "unknown.o", "importer.o")

    def archive(self, action, *objects):
        subprocess.run(TOOLS + ["ar", action, "combined.a", *objects], cwd=self.work, check=True)

    def compile(self, name, source, language="c++"):
        subprocess.run(TOOLS + ["clang", "-x", language, "-c", "-", "-o", name], cwd=self.work,
                       input=source, text=True, check=True)

    def rewrite(self, *args):
        return subprocess.run([sys.executable, "-B", ROOT / "Scripts/opencv-symbols.py", "combined.a", *args],
                              env=dict(os.environ, LLVM_OBJCOPY=self.tool), cwd=self.work, text=True, capture_output=True)

    def test_definitions_and_calls(self):
        self.assertIn("Unrenamed bundled symbol", self.rewrite("--check").stderr)
        result = self.rewrite()
        self.assertEqual(result.returncode, 0, result.stderr)
        (self.work / "bundled-symbols.map").unlink()
        self.assertEqual(self.rewrite("--check").returncode, 0)
        nm = subprocess.check_output(TOOLS + ["llvm-nm", "-g", "-j", "combined.a"], cwd=self.work, text=True)
        for fragment in ("future_codec", "direct_data", "orchard", "grove", "5Berry",
                         "novel_codec", "harvest", "TWN7harvest", "pairIi4name"):
            with self.subTest(fragment=fragment):
                matches = [line for line in nm.splitlines() if fragment in line]
                self.assertTrue(matches, fragment)
                self.assertTrue(all("legocv_" in line for line in matches), matches)
        self.assertIn("_zlibVersion" if APPLE else "zlibVersion", nm.splitlines())
        demangled = subprocess.check_output(TOOLS + ["llvm-nm", "-g", "-j", "-C", "combined.a"],
                                            cwd=self.work, text=True)
        self.assertIn("cv::keep()", demangled)
        self.assertIn("cv::client()", demangled)
        self.assertIn("cvflann::public_api()", demangled)
        self.assertIn("cvRound(double)", demangled)
        self.assertIn("_opencv_dnn_mlas_max_threads" if APPLE else "opencv_dnn_mlas_max_threads", nm.splitlines())
        self.assertIn("TWN2cv", nm)
        self.assertNotRegex(nm, r"legocv_.*TWN2cv")
        self.assertRegex(demangled, r"::swap(?:\[abi:\w+\])?<int>")
        self.assertRegex(demangled, r"::swap(?:\[abi:\w+\])?<cv::Value>")
        self.assertRegex(demangled, r"typeinfo name for std::(?:__\w+::)?pair<int, int>")

    def test_application_and_library_call_their_own_definition(self):
        result = self.rewrite()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.compile("app.o", """
            namespace cv { int from_library(); int (*provider())(); }
            namespace harvest { int weight() { return 37; } }
            extern "C" const char* zlibVersion() { return "app"; }
            int main() {
                if (cv::provider() == &harvest::weight) return 1;
                return harvest::weight() == 37 && cv::from_library() == 7 ? 0 : 2;
            }
        """)
        archive = (["-Wl,-force_load,combined.a"] if APPLE else
                   ["-Wl,--whole-archive", "combined.a", "-Wl,--no-whole-archive"])
        for inputs in (["app.o", *archive], [*archive, "app.o"]):
            subprocess.run(TOOLS + ["clang++", *inputs, "-o", "app"], cwd=self.work, check=True)
            subprocess.run([self.work / "app"], check=True)

    def test_audit_rejects_stale_call_and_missing_member(self):
        def rejected(fragment):
            audit = self.rewrite("--check")
            self.assertNotEqual(audit.returncode, 0)
            self.assertIn(fragment, audit.stderr)

        result = self.rewrite()
        self.assertEqual(result.returncode, 0, result.stderr)
        (self.work / "bundled-symbols.map").unlink()
        self.compile("stale.o", """
            namespace grove { int from_header(); }
            namespace cv { int stale() { return grove::from_header(); } }
        """)
        self.archive("rcs", "stale.o")
        rejected("Unrenamed reference")
        self.archive("d", "stale.o", "importer.o")
        rejected("imported")
        self.archive("rcs", "importer.o")
        self.archive("d", "unknown.o")
        rejected("legocv_direct_data")

    def test_missing_cpp_dependency(self):
        self.compile("missing.o", "namespace grove { int lost(); } int use() { return grove::lost(); }")
        self.archive("rcs", "missing.o")
        result = self.rewrite()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing definition", result.stderr)
        self.assertIn("lost", result.stderr)

    def test_prefix_collision(self):
        self.compile("collision.o", "int legocv_future_codec(void) { return 42; }", "c")
        self.archive("rcs", "collision.o")
        result = self.rewrite()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("prefix collision", result.stderr)

    def test_extra_definition_keeps_original_and_map(self):
        # A prefixed extra symbol passes the ownership check but changes the archive.
        self.compile("extra.o", "int legocv_extra(void) { return 42; }", "c")
        tool = self.work / "extra"
        tool.write_text(f'#!/bin/sh\nset -e\n{shlex.quote(self.tool)} "$@"\nar rcs "$3" extra.o\n')
        tool.chmod(0o700)
        self.tool = str(tool)
        original = (self.work / "combined.a").read_bytes()
        mapping = self.work / "bundled-symbols.map"
        mapping.write_text("previous map")
        result = self.rewrite()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unexpected change to archive", result.stderr)
        self.assertEqual((self.work / "combined.a").read_bytes(), original)
        self.assertEqual(mapping.read_text(), "previous map")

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
        self.assertFalse((self.work / "bundled-symbols.map").exists())


if __name__ == "__main__":
    unittest.main()
