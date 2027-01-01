"""Exercise the Apple build checks with tiny fixture archives."""

import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]


class AppleTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "local").mkdir(mode=0o700, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "local")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        shutil.copytree(ROOT / "Scripts", self.root / "Scripts")
        self.work = self.root / "scratch/apple"
        self.src = self.work / "opencv"
        self.src.mkdir(parents=True)
        (self.root / "local").symlink_to(self.work.parent)
        self.link = self.root / "checkout"
        self.link.symlink_to(self.root)
        self.env = dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}", JOBS="2", BLOCK="")
        # Stand in for configuration and installation. All Apple tools run normally.
        cmake = self.root / "cmake"
        cmake.write_text("""#!/bin/bash
if [[ $1 == --fresh ]]; then
    printf '%s\\n' "$@" > "$5.args"
    if [[ -n $BLOCK ]]; then echo "$$ $PPID" > "$5.pid"; exec sleep 30; fi
fi
""")
        cmake.chmod(0o700)

    def test_changed_ptcloud_header(self):
        include = self.root / "include/opencv2"
        include.mkdir(parents=True)
        (include / "ptcloud.hpp").write_text('#include <opencv2/ptcloud/viz3d.hpp>\n')
        (self.root / "hook.cmake").write_text("function(ocv_update_file)\nendfunction()\n"
            "include(Scripts/apple/INIT_MODULE_SOURCES_opencv_ptcloud.cmake)\n")
        result = subprocess.run(["cmake", "-P", "hook.cmake"], cwd=self.root, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"viz3d", result.stderr)

    def build_arch(self, target="macos15.0", value="ok"):
        lib = self.root / "install/lib"
        for folder, name, triple in [(lib, "first", "macos15.0"), (lib / "opencv5/3rdparty", "last", target)]:
            folder.mkdir(parents=True, exist_ok=True)
            # A named array can be placed in __const instead of __cstring.
            source = f'const char {name}[] = "{value if name == "last" else "ok"}";'
            sdk = "iphonesimulator" if triple.endswith("-simulator") else "macosx"
            subprocess.run(["xcrun", "--sdk", sdk, "clang", "-target", "x86_64-apple-" + triple, "-xc", "-c", "-",
                            "-o", name + ".o"], input=source, cwd=self.root, text=True, check=True)
            subprocess.run(["xcrun", "ar", "rcs", folder / (name + ".a"), name + ".o"], cwd=self.root, check=True)
        return subprocess.run([self.link / "Scripts/apple/build-arch.sh", "macosx", "x86_64", "1",
                               self.root / "install"], env=self.env, capture_output=True, text=True)

    def test_every_member(self):
        self.assertEqual(self.build_arch().returncode, 0)
        for target in ["ios15.0-simulator", "macos14.0", "macos10.13"]:
            with self.subTest(target=target):
                result = self.build_arch(target)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("last.o", result.stderr)

    def test_paths(self):
        self.assertEqual(self.build_arch(value="opencv2/core/private/cuda_stubs.hpp").returncode, 0)
        for value in ["/Volumes/example/foo.cpp", "/private/tmp/hello.cpp", "/buildfarm/job/source.cc"]:
            with self.subTest(value=value):
                self.assertNotEqual(self.build_arch(value=value).returncode, 0)

    def test_no_optional_nasm(self):
        self.assertEqual(self.build_arch().returncode, 0)
        args = (self.work / "macosx-x86_64.args").read_text().splitlines()
        self.assertIn("-DENABLE_LIBJPEG_TURBO_SIMD=OFF", args)

    def test_physical_paths(self):
        self.assertEqual(self.build_arch().returncode, 0)
        args = (self.work / "macosx-x86_64.args").read_text().splitlines()
        self.assertIn(str(self.src), args)
        self.assertIn(f"-DOPENCV_CMAKE_HOOKS_DIR={self.root}/Scripts/apple", args)

    def driver(self):
        # Local fixture repository, including a build product hidden by Git.
        subprocess.run(["git", "init", "-q", self.src], check=True)
        (self.src / ".git/info/exclude").write_text("*.junk\n.cache/\n")
        (self.src / ".cache").mkdir()
        (self.src / ".cache/data").touch()
        # Only the release pin is synthetic. Git itself checks the working tree.
        git = self.root / "git"
        git.write_text(f'''#!/bin/bash
source "{self.root}/Scripts/opencv.conf"
if [[ $3 == rev-parse ]]; then echo "$OPENCV_COMMIT"; else exec /usr/bin/git "$@"; fi
''')
        git.chmod(0o700)
        return [self.link / "Scripts/build-opencv-apple.sh", "--macos-only"]

    def test_ignored_source(self):
        (self.src / "extra.junk").touch()
        result = subprocess.run(self.driver(), env=self.env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("clean checkout", result.stderr)
        self.assertFalse(list(self.work.glob("*.args")))

    def test_reports_detected_options(self):
        # Stop at packaging with no libraries. The driver should have reported
        # the actual configuration from each builder's log by then.
        (self.root / "Scripts/apple/build-arch.sh").write_text(
            "#!/bin/bash\necho '--     Configuration: Debug'\necho '--     AVFoundation: NO'\n")
        result = subprocess.run(self.driver(), env=self.env, capture_output=True, text=True)
        self.assertEqual(result.stdout.count("Configuration: Debug"), 2)
        self.assertEqual(result.stdout.count("AVFoundation: NO"), 2)

    def test_interrupt_stops_both_configurations(self):
        with subprocess.Popen(self.driver(), env=dict(self.env, BLOCK="1"), start_new_session=True,
                              stdout=subprocess.DEVNULL) as build:
            try:
                for _ in range(100):
                    if len(list(self.work.glob("*.pid"))) == 2:
                        break
                    time.sleep(0.05)
                files = list(self.work.glob("*.pid"))
                self.assertEqual(len(files), 2)
                build.send_signal(signal.SIGINT)
                self.assertEqual(build.wait(timeout=5), 130)
                for f in files:
                    for pid in f.read_text().split():
                        with self.assertRaises(ProcessLookupError):
                            os.kill(int(pid), 0)
            finally:
                if build.poll() is None:
                    os.killpg(build.pid, signal.SIGTERM)


if __name__ == "__main__":
    unittest.main()
