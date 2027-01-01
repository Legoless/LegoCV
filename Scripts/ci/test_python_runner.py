"""Exercise unittest outcomes without skipping any of these tests."""

import unittest

from run_python_tests import passed


class RunnerTests(unittest.TestCase):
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
