"""Finds the pinned OpenCV source and OpenCV's own header parser inside it."""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONF = ROOT / "Scripts" / "opencv.conf"
DEFAULT_SOURCE = ROOT / "local" / "opencv"


class Pin:
    """The OpenCV release named in Scripts/opencv.conf."""

    def __init__(self, path=CONF):
        values = {}
        for line in path.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("\"'")
        self.version = values["OPENCV_VERSION"]
        self.repository = values["OPENCV_REPOSITORY"]
        self.commit = values["OPENCV_COMMIT"]
        self.modules = values["OPENCV_MODULES"].split(",")


def _git(path, *arguments):
    return subprocess.run(["git", "-C", str(path), *arguments], check=True,
                          capture_output=True, text=True).stdout.strip()


def find_source(pin, path=None):
    """Returns a checkout of the pinned commit, cloning it to local/ when there is none."""
    path = Path(path) if path else DEFAULT_SOURCE
    if not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        print(f"Fetching OpenCV {pin.version}", file=sys.stderr)
        subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", pin.version,
                        "-c", "advice.detachedHead=false", pin.repository, str(path)], check=True)
    commit = _git(path, "rev-parse", "HEAD")
    if commit != pin.commit:
        sys.exit(f"error: the OpenCV source is at {commit}, but opencv.conf pins {pin.commit}")
    changed = _git(path, "status", "--porcelain", "--untracked-files=normal", "--", "modules", "LICENSE", "COPYRIGHT")
    if changed:
        sys.exit(f"error: the OpenCV source has local changes:\n{changed}")
    return path


def load_header_parser(source):
    """Loads OpenCV's hdr_parser.py from the pinned source without copying it."""
    path = source / "modules" / "python" / "src2" / "hdr_parser.py"
    spec = importlib.util.spec_from_file_location("opencv_hdr_parser", path)
    module = importlib.util.module_from_spec(spec)
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


# The same headers OpenCV's own binding generators skip (modules/python/bindings/CMakeLists.txt).
_SKIPPED = re.compile(
    r"/core/fast_math\.hpp$|/core/cuda/|/core/hal/|/core/opencl/|/utils/trace\.hpp$"
    r"|\.inl\.h|_inl\.h|\.details\.h|\.private\.h|/private\.h|/legacy/|/detection_based_tracker\.hpp$"
    r"|/cuda|/cudev|/parallel/backend/")


def module_headers(source, module):
    """The public C++ headers of a module, as (absolute path, include path), sorted."""
    include = source / "modules" / module / "include"
    headers = []
    for path in sorted(include.rglob("*.hpp")):
        name = path.relative_to(include).as_posix()
        if not _SKIPPED.search("/" + name):
            headers.append((path, name))
    return headers
