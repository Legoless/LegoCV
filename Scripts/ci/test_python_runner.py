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

    def test_an_interrupted_run_fails_and_changed_arguments_do_not(self):
        cases = (("unittest.installHandler(); os.kill(os.getpid(), signal.SIGINT)", "self.fail('never ran')", False),
                 ("sys.argv[:] = ['tool', '--output', 'report.txt']", "sys.argv.clear()", True))
        with tempfile.TemporaryDirectory() as folder:
            for first, second, passes in cases:
                with self.subTest(first=first):
                    (Path(folder) / "test_sample.py").write_text(
                        "import os, signal, sys, unittest\n"
                        "class Checks(unittest.TestCase):\n"
                        f"    def test_a(self): {first}\n"
                        f"    def test_b(self): {second}\n")
                    runner = Path(__file__).with_name("run_python_tests.py")
                    result = subprocess.run([sys.executable, "-B", str(runner), folder],
                                            cwd=folder, text=True, capture_output=True)
                    self.assertEqual(result.returncode == 0, passes, result.stderr)
                    self.assertFalse((Path(folder) / "report.txt").exists())

    def test_only_a_nonempty_clean_run_passes(self):
        result = unittest.TestResult()
        self.assertFalse(passed(result))
        result.testsRun = 1
        self.assertTrue(passed(result))
        result.stop()
        self.assertFalse(passed(result))
        result.shouldStop = False
        for field in ("failures", "errors", "skipped", "expectedFailures", "unexpectedSuccesses"):
            with self.subTest(field=field):
                setattr(result, field, [self])
                self.assertFalse(passed(result))
                setattr(result, field, [])
