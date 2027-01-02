"""Exercise the shell driver without compiling a Swift package."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class SwiftDriverTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "local").mkdir(mode=0o700, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "local")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "Scripts/ci").mkdir(parents=True)
        (self.root / "Tests").mkdir()
        for name in ("test-swift.sh", "check_results.py"):
            shutil.copy(ROOT / "Scripts/ci" / name, self.root / "Scripts/ci")
        self.stub("Tests/check-mat-element.sh", "echo mat >> checks")
        self.stub("swift", r'''if [[ $1 == --version ]]; then exit 0; fi
if [[ ${!#} == list ]]; then echo Target.OtherTests/testOne; exit 0; fi
printf '%s\n' "$@" > arguments
while (( $# )); do
    if [[ $1 == --event-stream-output-path ]]; then : > "$2"; fi
    shift
done
echo "Test Case 'OtherTests.testOne' passed (0.001 seconds)."''')

    def stub(self, name, body):
        path = self.root / name
        path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
        path.chmod(0o700)

    def debug(self):
        env = dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}", GITHUB_STEP_SUMMARY="")
        return subprocess.run(["Scripts/ci/test-swift.sh", "debug"], cwd=self.root, env=env,
                              text=True, capture_output=True)

    def test_serial_xctest(self):
        result = self.debug()
        self.assertEqual(result.returncode, 0, result.stderr)
        args = (self.root / "arguments").read_text().splitlines()
        self.assertIn("--no-parallel", args)
        self.assertNotIn("--parallel", args)

    def test_all_client_checks_run_once(self):
        self.stub("Tests/check-client.sh", "echo client >> checks")
        self.stub("Tests/check-future.sh", "echo future >> checks")
        result = self.debug()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertCountEqual((self.root / "checks").read_text().splitlines(), ["mat", "client", "future"])

    def test_client_failure_stops_the_job(self):
        self.stub("Tests/check-client.sh", "exit 44")
        self.assertEqual(self.debug().returncode, 44)
        self.assertFalse((self.root / "arguments").exists())

    def test_a_new_client_check_cannot_replace_the_mat_element_check(self):
        self.stub("Tests/check-future.sh", "exit 0")
        (self.root / "Tests/check-mat-element.sh").unlink()
        result = self.debug()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("check-mat-element.sh", result.stderr)

    def test_generated_bindings_require_the_client_check(self):
        (self.root / "Scripts/generate").mkdir()
        (self.root / "Scripts/generate/generate.py").touch()
        result = self.debug()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("check-client.sh", result.stderr)
