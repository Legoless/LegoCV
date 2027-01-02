"""Exercise unittest outcomes without skipping any of these tests."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from run_python_tests import passed


class RunnerTests(unittest.TestCase):
    def test_exit_zero_during_discovery_or_fixtures_is_a_failure(self):
        root = Path(__file__).resolve().parents[2]
        (root / "local").mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root / "local") as folder:
            sample = Path(folder) / "test_sample.py"
            for hook in ("setUpClass", "tearDownClass", "tearDownModule", "load_tests", "os._exit"):
                with self.subTest(hook=hook):
                    source = ("import os, sys, unittest\n"
                              "class Checks(unittest.TestCase):\n"
                              "    def test_sample(self): self.fail('before teardown')\n")
                    if hook.endswith("Class"):
                        source += f"    @classmethod\n    def {hook}(cls): sys.exit(0)\n"
                    elif hook == "os._exit":
                        source += "def tearDownModule(): os._exit(0)\n"
                    else:
                        source += f"def {hook}(*args): sys.exit(0)\n"
                    sample.write_text(source)
                    result = subprocess.run([sys.executable, "-B", "Scripts/ci/run_python_tests.py", folder],
                                            cwd=root, text=True, capture_output=True)
                    self.assertNotEqual(result.returncode, 0, result.stderr)
                    self.assertIn("exited early", result.stderr)
                    if hook.startswith("tearDown"):
                        self.assertIn("FAIL", result.stderr)

    def test_only_a_nonempty_clean_run_passes(self):
        result = unittest.TestResult()
        self.assertFalse(passed(result))
        result.testsRun = 1
        self.assertTrue(passed(result))
        for field in ("failures", "errors", "skipped", "expectedFailures", "unexpectedSuccesses"):
            with self.subTest(field=field):
                setattr(result, field, [self])
                self.assertFalse(passed(result))
                setattr(result, field, [])
