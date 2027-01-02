"""Exercise the Apple build checks with tiny fixture archives."""

import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]


def reset_signals():
    # A test runner launched with & can pass an ignored SIGINT to the driver.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_DFL)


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
        self.env.setdefault("LLVM_OBJCOPY", str(ROOT / "Scripts/apple/llvm-objcopy.sh"))
        self.stub("cmake", """if [[ $1 == --fresh ]]; then
    printf '%s\\n' "$@" > "$5.args"
    mkdir -p "$5"
    if [[ -n $BLOCK ]]; then echo "$$ $PPID" > "$5.pid"; exec sleep 30; fi
fi""")

    def stub(self, name, body):
        tool = self.root / name
        tool.write_text("#!/bin/bash\n" + body + "\n")
        tool.chmod(0o700)

    def test_cached_objcopy_is_verified_before_execution(self):
        arch = "aarch64" if os.uname().machine == "arm64" else "x86_64"
        cache = self.work / f"llvm-tools-1.93.0-{arch}-apple-darwin"
        cache.mkdir()
        self.stub(cache / "llvm-objcopy", 'touch ran-unverified-tool')
        result = subprocess.run([self.root / "Scripts/apple/llvm-objcopy.sh", "--version"],
                                cwd=self.root, capture_output=True)
        self.assertFalse((self.root / "ran-unverified-tool").exists())
        self.assertNotEqual(result.returncode, 0)

    def test_symbol_audit_checks_the_non_native_architecture(self):
        for arch in ("arm64", "x86_64"):
            name = "legocv_private" if arch == os.uname().machine else "missed_dependency"
            subprocess.run(["xcrun", "--sdk", "macosx", "clang", "-arch", arch, "-xc", "-c", "-",
                            "-o", arch + ".o"], input=f"int {name}(void) {{ return 1; }}",
                           cwd=self.root, text=True, check=True)
            subprocess.run(["xcrun", "ar", "rcs", arch + ".a", arch + ".o"], cwd=self.root, check=True)
        subprocess.run(["xcrun", "lipo", "-create", "arm64.a", "x86_64.a", "-output", "both.a"],
                       cwd=self.root, check=True)
        result = subprocess.run(["xcrun", "python3", "Scripts/opencv-symbols.py", "--check", "both.a"],
                                cwd=self.root, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missed_dependency", result.stderr)

    def test_changed_ptcloud_header(self):
        include = self.root / "include/opencv2"
        include.mkdir(parents=True)
        (include / "ptcloud.hpp").write_text('#include <opencv2/ptcloud/viz3d.hpp>\n')
        (self.root / "hook.cmake").write_text("function(ocv_update_file)\nendfunction()\n"
            "include(Scripts/apple/INIT_MODULE_SOURCES_opencv_ptcloud.cmake)\n")
        result = subprocess.run(["cmake", "-P", "hook.cmake"], cwd=self.root, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"viz3d", result.stderr)

    def build_arch(self, target="macos15.0", value="ok", arch="x86_64", code=None, flags=()):
        lib = self.root / "install/lib"
        for folder, name, triple in [(lib, "first", "macos15.0"), (lib / "opencv5/3rdparty", "last", target)]:
            folder.mkdir(parents=True, exist_ok=True)
            # A named array can be placed in __const instead of __cstring.
            source = f'const char {name}[] = "{value if name == "last" else "ok"}";'
            if code and name == "last":
                source = code.replace("PATH", value)
            sdk = "iphonesimulator" if triple.endswith("-simulator") else "macosx"
            extra = flags if name == "last" else ()
            subprocess.run(["xcrun", "--sdk", sdk, "clang", "-O2", "-target", arch + "-apple-" + triple, *extra, "-xc", "-c", "-",
                            "-o", name + ".o"], input=source, cwd=self.root, text=True, check=True)
            subprocess.run(["xcrun", "ar", "rcs", folder / (name + ".a"), name + ".o"], cwd=self.root, check=True)
        return subprocess.run([self.link / "Scripts/apple/build-arch.sh", "macosx", arch, "1",
                               self.root / "install"], env=self.env, capture_output=True, text=True)

    def test_every_member(self):
        self.assertEqual(self.build_arch().returncode, 0)
        names = subprocess.check_output(["xcrun", "llvm-nm", "-gjU", self.root / "install/libCOpenCV.a"],
                                        text=True).splitlines()
        self.assertIn("_legocv_first", names)
        self.assertIn("_legocv_last", names)
        for target in ["ios15.0-simulator", "macos14.0", "macos10.13"]:
            with self.subTest(target=target):
                result = self.build_arch(target)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("last.o", result.stderr)

    def test_missing_c_and_assembly_providers(self):
        providers = self.root / "install/lib/first.a"
        providers.parent.mkdir(parents=True)
        for member, name, language, source in (
            ("crc32.c.o", "crc32", "c", "unsigned long crc32(void) { return 1; }"),
            ("SgemmKernelNeon.S.o", "MlasSgemmKernelAdd", "assembler",
             ".globl _MlasSgemmKernelAdd\n_MlasSgemmKernelAdd:\nret\n"),
        ):
            with self.subTest(member=member):
                subprocess.run(["xcrun", "--sdk", "macosx", "clang", "-target", "arm64-apple-macos15.0",
                                "-x", language, "-c", "-", "-o", member],
                               input=source, cwd=self.root, text=True, check=True)
                subprocess.run(["xcrun", "ar", "rcs", providers, member], cwd=self.root, check=True)
                caller = f"extern unsigned long {name}(void); unsigned long call(void) {{ return {name}(); }}"
                result = self.build_arch(arch="arm64", code=caller)
                self.assertEqual(result.returncode, 0, result.stderr)

                # Lost after rewriting: the standalone audit sees a dangling prefixed call.
                output = self.root / "install/libCOpenCV.a"
                subprocess.run(["xcrun", "ar", "d", output, member], check=True)
                audit = subprocess.run(["xcrun", "python3", self.root / "Scripts/opencv-symbols.py",
                                        "--check", output], capture_output=True, text=True)
                self.assertNotEqual(audit.returncode, 0)
                self.assertIn("_legocv_" + name, audit.stderr)

                # Lost before rewriting: the caller still uses the original C name.
                subprocess.run(["xcrun", "ar", "d", providers, member], check=True)
                result = self.build_arch(arch="arm64", code=caller)
                self.assertNotEqual(result.returncode, 0)
                if name == "crc32":
                    self.assertIn("unprefixed zlib symbol: _crc32", result.stderr)
                else:
                    self.assertIn("_MlasSgemmKernelAdd", result.stderr)

    def test_member_without_load_commands(self):
        self.assertEqual(self.build_arch().returncode, 0)
        # A valid x86_64 MH_OBJECT header with ncmds and sizeofcmds both zero.
        empty = self.root / "empty.o"
        empty.write_bytes(struct.pack("<8I", 0xfeedfacf, 0x01000007, 3, 1, 0, 0, 0, 0))
        lib = self.root / "install/libCOpenCV.a"
        subprocess.run(["xcrun", "ar", "rcs", lib, empty], check=True)
        result = subprocess.run(["xcrun", "python3", self.root / "Scripts/apple/check-archive.py",
                                 lib, "macosx", "15.0"], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expected 3 Mach-O objects, inspected 2", result.stderr)

    def test_paths(self):
        self.assertEqual(self.build_arch(value="opencv2/core/private/cuda_stubs.hpp").returncode, 0)
        for value in ["/Volumes/example/foo.cpp", "/private/tmp/hello.cpp", "/buildfarm/job/source.cc"]:
            with self.subTest(value=value):
                self.assert_path_rejected(value)

    def test_window_symbol(self):
        result = self.build_arch(code="void imshow(void) {}")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("window API", result.stderr)

    def assert_path_rejected(self, value, **kwargs):
        result = self.build_arch(value=value, **kwargs)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("last.o", result.stderr)
        self.assertIn(value, result.stderr)

    def test_private_paths_anywhere_in_object(self):
        cases = [
            ("/buildfarm/job/source.cc", 'const char *f(void) { return "PATH"; }'),
            ("/Users/example/tail.cc", 'extern int g(const char*); int f(void) { return g("PATH"); }'),
            ("/Volumes/example/data.cc", 'const struct { double d; char p[64]; } x = {1., "PATH"};'),
            ("/home/example/stop.cc", 'extern _Noreturn void g(const char*); void f(void) { g("PATH"); }'),
            ("/private/job/first.cc", 'const char s[] = "PATH";'),
            ("/tmp/build.x/job/source.cc", 'const char s[] = "prefixPATH:suffix";'),
        ]
        for arch in ("arm64", "x86_64"):
            for value, code in cases:
                with self.subTest(arch=arch, value=value):
                    self.assert_path_rejected(value, arch=arch, code=code)

    def test_unfamiliar_paths(self):
        for arch in ("arm64", "x86_64"):
            for path in ("/custom-build/worktree/generated/a.cpp", "/runner/_work/LegoCV/deps/OpenCV",
                         "/Developer/Xcode.app/SDKs/MacOSX.sdk/usr/include/header.h"):
                with self.subTest(arch=arch, path=path):
                    self.assert_path_rejected(path, arch=arch, code='#line 1 "PATH"\nconst char *f(void) { return __FILE__; }')
            self.assert_path_rejected("/unusual root/paths/constant.cc", arch=arch)
            for code in ('const char *f(void) { return "/usr/lib/swift:PATH"; }',
                         'const char *f(void) { return "-I/usr/lib/swift -IPATH"; }',
                         'const char a[] = "-LPATH";', 'const char a[] = "-FPATH";',
                         '__thread char a[] = "-F/System/Library/Frameworks -DROOT=PATH";'):
                with self.subTest(arch=arch, code=code):
                    self.assert_path_rejected("/Library/BuildAgent/work", arch=arch, code=code)

    def test_release_sections(self):
        for arch in ("arm64", "x86_64"):
            for section, code, flags in [
                ("__DWARF", "int f(void) { return 1; }", ("-g", "-isysroot", "/", "-fdebug-compilation-dir=.")),
                ("__ustring", 'const unsigned short *f(void) { return u"hello"; }', ()),
            ]:
                with self.subTest(arch=arch, section=section):
                    result = self.build_arch(arch=arch, code=code, flags=flags)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("last.o", result.stderr)
                    self.assertIn(section, result.stderr)

    def test_allowed_paths(self):
        for arch in ("arm64", "x86_64"):
            for code in ('const char *f(void) { return "/tmp/"; }',
                         'const char a[] = "/usr/lib/swift:/System/Library/Frameworks";',
                         r'const char a[] = "ok\0/tmp/\0/tmp/\0/tmp/__opencv_temp.XXXXXX";',
                         r'const char a[] = "/opencv/build\0/usr/lib/libz.1.dylib\0/System/Library/Frameworks/Foundation.framework";'):
                with self.subTest(arch=arch, code=code):
                    result = self.build_arch(arch=arch, code=code)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_jpeg_simd(self):
        for arch, setting in [("arm64", "ON"), ("x86_64", "OFF")]:
            self.assertEqual(self.build_arch(arch=arch).returncode, 0)
            args = (self.work / f"macosx-{arch}.args").read_text().splitlines()
            self.assertIn("-DENABLE_LIBJPEG_TURBO_SIMD=" + setting, args)

    def test_visionos_file_support(self):
        (self.root / "CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.16)
project(Check NONE)
include(Scripts/apple/POST_OPTIONS.cmake)
get_directory_property(flags COMPILE_DEFINITIONS)
message(STATUS "Flags: ${flags}, DNN plugins: ${DNN_ENABLE_PLUGINS}")
""")
        # Stop at configure and replay the driver's XROS setting in the hook.
        self.stub("cmake", 'printf "%s\\n" "$@"\nexit 23')
        for sdk in ("macosx", "iphoneos", "iphonesimulator", "xros", "xrsimulator"):
            with self.subTest(sdk=sdk):
                driver = subprocess.run([self.link / "Scripts/apple/build-arch.sh", sdk, "arm64", "1",
                                         self.root / "install"], env=self.env, capture_output=True, text=True)
                self.assertEqual(driver.returncode, 23, driver.stderr)
                args = driver.stdout.splitlines()
                self.assertIn("-DCMAKE_OSX_SYSROOT=" + sdk, args)
                vision = sdk in ("xros", "xrsimulator")
                xros = [arg for arg in args if arg.startswith("-DXROS=")]
                self.assertEqual(xros, ["-DXROS=ON" if vision else "-DXROS=OFF"])
                result = subprocess.run(["cmake", "-S", ".", "-B", sdk, *xros,
                                         f"-DIOS={int(sdk.startswith('iphone'))}"], cwd=self.root,
                                        check=True, capture_output=True, text=True)
                self.assertEqual("OPENCV_HAVE_FILESYSTEM_SUPPORT=1" in result.stdout, vision)
                self.assertEqual("DNN plugins: OFF" in result.stdout, vision)

    def test_physical_paths(self):
        self.assertEqual(self.build_arch().returncode, 0)
        args = (self.work / "macosx-x86_64.args").read_text().splitlines()
        self.assertIn(str(self.src), args)
        self.assertIn(f"-DOPENCV_CMAKE_HOOKS_DIR={self.root}/Scripts/apple", args)

    def driver(self):
        # Local fixture repository, including a build product hidden by Git.
        subprocess.run(["git", "init", "-q", self.src], check=True)
        (self.src / ".git/info/exclude").write_text("*.junk\n.cache/\n")
        (self.src / ".cache").mkdir(exist_ok=True)
        (self.src / ".cache/data").touch()
        # Only the release pin is synthetic. Git itself checks the working tree.
        self.stub("git", '''source Scripts/opencv.conf
if [[ $3 == rev-parse ]]; then echo "$OPENCV_COMMIT"; else exec /usr/bin/git "$@"; fi''')
        return [self.link / "Scripts/build-opencv-apple.sh", "--macos-only"]

    def test_ignored_source(self):
        (self.src / "extra.junk").mkdir()
        (self.src / "extra.junk/hidden.cpp").touch()
        result = subprocess.run(self.driver(), env=self.env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("clean checkout", result.stderr)
        self.assertIn("extra.junk/hidden.cpp", result.stderr)
        self.assertNotIn(".cache/", result.stderr)
        self.assertFalse(list(self.work.glob("*.args")))

    def test_reports_options_without_closing_the_interactive_shell(self):
        # Stop at packaging with no libraries. The driver should have reported
        # the actual configuration from each builder's log by then.
        self.stub("Scripts/apple/build-arch.sh", "echo '--     Configuration: Debug'\necho '--     AVFoundation: NO'")
        env = dict(self.env, DRIVER=str(self.driver()[0]), HISTFILE="/dev/null", PROMPT_COMMAND="")
        # A private pseudo-terminal lets Bash exercise real job control.
        with subprocess.Popen(["/usr/bin/script", "-q", "/dev/null", "/bin/bash", "--noprofile", "--norc", "-i"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              env=env, text=True) as shell:
            shell.stdin.write('"$DRIVER" --macos-only &\n')
            shell.stdin.flush()
            for _ in range(100):
                if (self.work / "macosx-x86_64.log").exists() and not list(self.work.glob("stage.*")):
                    break
                time.sleep(0.05)
            output, _ = shell.communicate('printf "%s%s\\n" SHELL SURVIVED; exit 0\n', timeout=5)
        self.assertIn("SHELLSURVIVED", output)
        self.assertEqual(output.count("Configuration: Debug"), 2)
        self.assertEqual(output.count("AVFoundation: NO"), 2)

    def test_missing_configuration(self):
        self.stub("Scripts/apple/build-arch.sh", "exit 0")
        result = subprocess.run(self.driver(), env=self.env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("configuration", result.stderr.lower())
        self.assertIn("macosx-arm64.log", result.stderr)

    def test_architecture_failure_stops_the_build(self):
        driver = self.driver()
        self.stub("Scripts/apple/build-arch.sh", '''echo "$2 $3" >> local/apple/calls
echo "log for $2"
if [[ $2 == "$FAIL" ]]; then exit 23; fi
echo "--     Configuration: Release"''')
        calls = self.work / "calls"
        for arch, expected in [("arm64", ["arm64 2"]), ("x86_64", ["arm64 2", "x86_64 2"])]:
            with self.subTest(arch=arch):
                calls.write_text("")
                (self.work / "macosx-x86_64.log").write_text("stale output\n")
                result = subprocess.run(driver, env=dict(self.env, FAIL=arch), capture_output=True, text=True)
                self.assertEqual(result.returncode, 23)
                self.assertEqual(calls.read_text().splitlines(), expected)
                self.assertEqual(result.stderr.strip(), "log for " + arch)
                self.assertFalse(list(self.work.glob("stage.*")))

    def stub_packaging(self):
        self.stub("Scripts/apple/build-arch.sh", 'echo "--     Configuration: Release"\nmkdir -p "$4/include/opencv5"')
        self.stub("xcrun", 'if [[ $1 == lipo && $2 == -create ]]; then touch "${@: -1}"; fi')
        self.stub("xcodebuild", 'mkdir -p "${@: -1}"')
        self.stub("cp", "exit 0")
        self.stub("rm", 'if [[ $2 == */stage.* ]]; then echo cleanup >> local/apple/cleanups; fi\nexec /bin/rm "$@"')

    def test_interrupt_after_backing_up_relative_symlink(self):
        self.stub_packaging()
        self.stub("mv", '/bin/mv "$@" || exit 1\nif [[ $2 == */previous ]]; then kill -INT "$PPID"; fi')
        old = self.root / "Artifacts/COpenCV.xcframework"
        (old.parent / "good").mkdir(parents=True)
        driver = self.driver()
        for target in ("good", "missing"):
            with self.subTest(target=target):
                old.symlink_to(target)
                result = subprocess.run(driver, env=self.env, preexec_fn=reset_signals, capture_output=True)
                self.assertEqual(result.returncode, 130, result.stderr)
                self.assertTrue(old.is_symlink())
                self.assertEqual(os.readlink(old), target)
                self.assertEqual(old.is_dir(), target == "good")
                self.assertEqual((self.work / "cleanups").read_text().splitlines(), ["cleanup"])
                old.unlink()
                (self.work / "cleanups").unlink()

    def test_interrupted_install_restores_previous_framework(self):
        self.stub_packaging()
        # Simulate a partially copied destination, then another Ctrl-C during rollback.
        self.stub("mv", '''case "$1" in
    /*/COpenCV.xcframework) mkdir -p Artifacts/COpenCV.xcframework/partial
                           kill -INT "$PPID"; exit 1 ;;
    */previous) kill -INT "$PPID" "$$" ;;
esac
exec /bin/mv "$@"''')
        old = self.root / "Artifacts/COpenCV.xcframework"
        old.mkdir(parents=True)
        (old / "original").touch()
        result = subprocess.run(self.driver(), env=self.env, preexec_fn=reset_signals, capture_output=True)
        self.assertEqual(result.returncode, 130, result.stderr)
        self.assertEqual(list(old.iterdir()), [old / "original"])
        self.assertFalse(list(self.work.glob("stage.*")))
        self.assertFalse(list(old.parent.glob(".opencv.*")))
        self.assertEqual((self.work / "cleanups").read_text().splitlines(), ["cleanup"])

    def test_interrupt_during_configuration(self):
        driver = self.driver()
        old = self.root / "Artifacts/COpenCV.xcframework/original"
        old.parent.mkdir(parents=True)
        old.touch()
        ready = self.work / "macosx-arm64.pid"
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            with self.subTest(signal=sig), subprocess.Popen(
                driver, env=dict(self.env, BLOCK="1"), preexec_fn=reset_signals,
                start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ) as build:
                try:
                    for _ in range(100):
                        if ready.exists():
                            break
                        time.sleep(0.05)
                    self.assertTrue(ready.exists())
                    os.killpg(build.pid, sig)  # Like Ctrl-C, signal the foreground job.
                    self.assertEqual(build.wait(timeout=5), 128 + sig)
                    self.assertTrue(old.is_file())
                    self.assertFalse(list(self.work.glob("stage.*")))
                    for pid in ready.read_text().split():
                        with self.assertRaises(ProcessLookupError):
                            os.kill(int(pid), 0)
                    ready.unlink()
                finally:
                    if build.poll() is None:
                        os.killpg(build.pid, signal.SIGKILL)


if __name__ == "__main__":
    unittest.main()
