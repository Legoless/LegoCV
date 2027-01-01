"""Run one Python test directory with the same pass policy as the package."""

import sys
import unittest


def passed(result):
    return (result.testsRun > 0 and result.wasSuccessful() and not result.skipped
            and not result.expectedFailures and not result.unexpectedSuccesses)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(sys.argv[1])
    if not passed(unittest.TextTestRunner(verbosity=2).run(suite)):
        sys.exit("Python tests must run and pass without skips or expected failures.")
