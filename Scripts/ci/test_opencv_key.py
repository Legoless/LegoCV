"""Run the actual key command against a tiny checkout and controlled tools."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class KeyTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "local").mkdir(mode=0o700, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "local")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(ROOT / "Scripts", self.root / "Scripts", ignore=shutil.ignore_patterns("generate", "tests"))
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_") and k != "ASM_NASM"}
        self.env["PATH"] = f"{self.root}:/usr/bin:/bin"
        for args in (["init", "-q"], ["add", "Scripts"]):
            subprocess.run(["git", *args], cwd=self.root, env=self.env, check=True)
        self.stub("uname", 'if [[ $1 == -s ]]; then echo Darwin; else echo arm64; fi')
        self.stub("xcodebuild", 'if [[ $DEVELOPER_DIR == invalid ]]; then exit 1; fi; echo Xcode-27.3')
        for name in ("xcrun", "cmake", "ninja"):
            self.stub(name, "echo version-1")

    def stub(self, name, script):
        path = self.root / name
        path.write_text("#!/bin/bash\n" + script + "\n")
        path.chmod(0o700)
        return str(path)

    def key(self, success=True, **env):
        result = subprocess.run(["Scripts/ci/opencv-key.sh"], cwd=self.root, env=dict(self.env, **env),
                                text=True, capture_output=True)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertRegex(result.stdout, r"^opencv-Darwin-arm64-[0-9a-f]{64}\n$")
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertEqual(result.stdout, "")
        return result.stdout

    def test_missing_tracked_file(self):
        (self.root / "Scripts/apple/build-arch.sh").unlink()
        self.key(False)

    def test_failed_version(self):
        self.key(False, DEVELOPER_DIR="invalid")

    def test_failed_file_hash(self):
        self.stub("shasum", 'if (( $# > 2 )); then exit 2; fi; exec /usr/bin/shasum "$@"')
        self.key(False)

    def test_failed_digest(self):
        self.stub("shasum", 'if (( $# == 2 )); then exit 2; fi; exec /usr/bin/shasum "$@"')
        self.key(False)

    def test_failed_list(self):
        self.stub("git", "exit 1")
        self.key(False)

    def test_assembler_and_build_inputs(self):
        initial = self.key()
        first = self.stub("nasm", "echo NASM version 2.16")
        a = self.key()
        self.assertNotEqual(initial, a)
        other = self.stub("alternative", "echo NASM version 2.16")
        self.assertEqual(self.key(ASM_NASM=other), a)
        self.stub("nasm", "echo NASM version 2.17")
        b = self.key(ASM_NASM=first)
        self.assertNotEqual(b, a)
        self.assertEqual(self.key(ASM_NASM=other), a)
        self.stub("nasm", "exit 1")
        self.key(False)
        pin = self.root / "Scripts/opencv.conf"
        pin.write_text(pin.read_text().replace("OPENCV_VERSION=", "OPENCV_VERSION=test-"))
        c = self.key(ASM_NASM=other)
        self.assertNotEqual(c, a)
        with (self.root / "Scripts/linux/build.sh").open("a") as script:
            script.write("\n# Changed build flags\n")
        self.assertNotEqual(self.key(ASM_NASM=other), c)

    def test_new_build_helpers_are_inputs_by_default(self):
        key = self.key()
        for name in ("rewrite-archive.py", "tools/symbols.sh"):
            helper = self.root / "Scripts" / name
            helper.parent.mkdir(exist_ok=True)
            helper.write_text("# First revision\n")
            subprocess.run(["git", "add", helper], cwd=self.root, env=self.env, check=True)
            added = self.key()
            self.assertNotEqual(key, added)
            helper.write_text("# Second revision\n")
            key = self.key()
            self.assertNotEqual(added, key)

    def test_nonbuild_changes_reuse_opencv(self):
        key = self.key()
        for name in ("apple/README.md", "linux/test.sh", "tests/test_helper.py",
                     "generate/generate.py", "ci/check_results.py"):
            path = self.root / "Scripts" / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("# Test or documentation change\n")
        subprocess.run(["git", "add", "Scripts"], cwd=self.root, env=self.env, check=True)
        self.assertEqual(self.key(), key)

    def test_linux_build_must_install_the_planned_versions(self):
        self.stub("uname", 'if [[ $1 == -s ]]; then echo Linux; else echo x86_64; fi')
        self.stub("docker", 'echo "Inst nasm (2.16 Ubuntu [amd64])"; echo "Inst g++ [11] (12 Ubuntu [amd64])"')
        subprocess.run(["Scripts/ci/opencv-key.sh"], cwd=self.root, env=self.env, check=True, capture_output=True)
        verify = ["python3", "Scripts/ci/linux-packages.py", "--verify", "local/ci/linux-packages.txt"]
        log = "Setting up g++:amd64 (12) ...\nSetting up nasm (2.16) ...\n"
        for output in (log, "", log.replace("2.16", "2.17"), log.splitlines()[0]):
            with self.subTest(output=output):
                check = subprocess.run(verify, cwd=self.root, input=output, text=True, capture_output=True)
                self.assertEqual(check.returncode == 0, output == log, check.stderr)
        self.stub("docker", 'echo "Inst nasm (2.16 Ubuntu [amd64])"; exit 1')
        self.key(False)
