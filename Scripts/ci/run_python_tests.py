"""Run one Python test directory with the same pass policy as the package."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def passed(result):
    return (result.testsRun > 0 and result.wasSuccessful() and not result.skipped
            and not result.expectedFailures and not result.unexpectedSuccesses)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        # os._exit(0) ends the process before any check. Only a clean, finished run leaves the marker.
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / "passed"
            code = subprocess.call([sys.executable, "-B", __file__, sys.argv[1], str(marker)])
            sys.exit(code or (None if marker.exists() else "Python test process exited early."))
    try:
        suite = unittest.defaultTestLoader.discover(sys.argv[1])
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    except SystemExit as error:
        # Discovery and class or module fixtures can exit before unittest returns a result.
        sys.exit(f"Python test discovery or execution exited early ({error.code!r}).")
    if not passed(result):
        sys.exit("Python tests must run and pass without skips or expected failures.")
    Path(sys.argv[2]).touch()
