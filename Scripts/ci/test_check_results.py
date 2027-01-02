"""Small reports with the same identifiers as SwiftPM and xcresulttool."""

from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from check_results import summarize, swift_results, xcode_results


def event(kind, identifier=None):
    return {"kind": "event", "payload": {"kind": kind, "testID": identifier}}


def stream(names, repeats=0):
    records = [event("runStarted")]
    for name in names.splitlines():
        identifier = name + "/File.swift:1:1"
        records.append({"kind": "test", "payload": {"kind": "function", "id": identifier,
                                                     "isParameterized": repeats > 0}})
        records.append(event("testStarted", identifier))
        for _ in range(repeats):
            records.extend([event("testCaseStarted", identifier), event("testCaseEnded", identifier)])
        records.append(event("testEnded", identifier))
    return records + [event("runEnded")]


class ResultTests(unittest.TestCase):
    def test_known_issues_and_expected_failures(self):
        test = "Target.Suite/one()"
        report = ET.fromstring('<testsuite><testcase classname="Target.Suite" name="one()"/></testsuite>')
        for log in ("Test one() recorded a known issue at Example.swift:2:1",
                    "Test run with 1 test passed with 1 known issue.",
                    "XCTExpectFailure: matcher accepted Assertion Failure",
                    "Example.swift:16: Expected failure in -[Target.Suite one]: failed"):
            with self.subTest(log=log), self.assertRaisesRegex(ValueError, "expected failure"):
                swift_results(test, [report], log, stream(test))
        outcome = {"nodeType": "Test Case", "name": "one()", "nodeIdentifier": "Suite/one()",
                   "result": "Expected Failure"}
        with self.assertRaises(ValueError):
            self.xcode([outcome])
        for kind in ("Expected Failure", "Known Issue", "Skip Message", "Failure Message"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, kind):
                outcome.update(result="Passed", children=[{"nodeType": kind, "name": "fixture"}])
                self.xcode([outcome])

    def test_swift_case_events(self):
        test = "Target.Suite/input(_:)"
        report = ET.fromstring('<testsuite><testcase classname="Target.Suite" name="input(_:)"/></testsuite>')
        events = stream(test, 3)
        events.insert(0, {"kind": "test", "payload": {"kind": "suite", "id": "Target.Suite"}})
        events.insert(2, event("testStarted", "Target.Suite"))
        events.insert(-1, event("testEnded", "Target.Suite"))
        self.assertEqual(swift_results(test, [report], events=events), (1, 1, 3))
        for kind in ("testCaseEnded", "testEnded", "runEnded"):
            shortened = [e for e in events if e["payload"]["kind"] != kind]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                swift_results(test, [report], events=shortened)
        for kind in ("issueRecorded", "testSkipped", "testCancelled", "testCaseCancelled"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, kind):
                swift_results(test, [report], events=events + [event(kind)])

    def test_summary(self):
        local = Path(__file__).resolve().parents[2] / "local"
        local.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=local) as folder:
            path = Path(folder) / "summary"
            with patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(path)), redirect_stdout(StringIO()):
                summarize("macOS", "debug", (3, 10, 15))
                summarize("macOS", "release", (3, 10, 13))
            text = path.read_text()
            self.assertEqual(text.count("| Platform | Configuration | Suites | Tests | Cases |"), 1)
            self.assertIn("| macOS | debug | 3 | 10 | 15 |", text)
            self.assertIn("| macOS | release | 3 | 10 | 13 |", text)

    def test_duplicate_discovery(self):
        xml = '<testcase classname="Target.Suite" name="one()"/>'
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            swift_results("Target.Suite/one()\n" * 2, [ET.fromstring(f"<testsuite>{xml}{xml}</testsuite>")])
        case = {"nodeType": "Test Case", "name": "one()", "nodeIdentifier": "Suite/one()", "result": "Passed"}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.xcode([case, case], count=2)

    def xcode(self, cases, count=1):
        plan = {"enabledTests": [{"identifier": "Target/Suite/one()"}] * count, "disabledTests": []}
        suite = {"nodeType": "Test Suite", "name": "Suite", "children": cases}
        bundle = {"nodeType": "Unit test bundle", "name": "Target", "children": [suite]}
        return xcode_results({"values": [plan], "errors": []}, {"testNodes": [bundle]})

    def test_xcode_arguments(self):
        case = {"nodeType": "Test Case", "name": "one()", "nodeIdentifier": "Suite/one()", "result": "Passed"}
        case["children"] = [{"nodeType": "Arguments", "name": "1"}]
        with self.assertRaises(ValueError):
            self.xcode([case])
        case["children"] = [{"nodeType": "Arguments", "name": v, "result": "Passed"} for v in ("1", "2")]
        self.assertEqual(self.xcode([case]), (1, 1, 2))

    def test_free_and_nested_functions(self):
        names = "Target.free()\nTarget.Outer/Inner/nested()\n"
        report = ET.fromstring("""
            <testsuite tests="2">
              <testcase classname="Target" name="free()"/>
              <testcase classname="Target.Outer.Inner" name="nested()"/>
            </testsuite>""")
        self.assertEqual(swift_results(names, [report], events=stream(names)), (0, 2, 2))

    def test_xctest_console(self):
        for case in ("-[Target.Suite testOne]", "Suite.testOne"):
            for status in ("passed", "skipped"):
                with self.subTest(case=case, status=status):
                    log = f"Test Case '{case}' {status} (0.001 seconds).\n"
                    if status == "passed":
                        self.assertEqual(swift_results("Target.Suite/testOne", [], log), (1, 1, 1))
                    else:
                        with self.assertRaisesRegex(ValueError, "skipped"):
                            swift_results("Target.Suite/testOne", [], log)

    def test_parallel_xctest_skip_disguised_as_a_pass(self):
        # SwiftPM can write a second, passing xUnit report for a skipped XCTest
        # in parallel mode. Only the Swift Testing function emitted events.
        swift = "Target.Suite/passes()"
        inventory = "Target.OtherTests/testOne\n" + swift
        report = ET.fromstring('<testsuite><testcase classname="Target.Suite" name="passes()"/></testsuite>')
        hidden = ET.fromstring('<testsuite><testcase classname="Target.OtherTests" name="testOne"/></testsuite>')
        serial = "Test Case '-[Target.OtherTests testOne]' passed (0.001 seconds)."
        self.assertEqual(swift_results(inventory, [report], serial, stream(swift)), (1, 2, 2))
        parallel = "[1/1] Testing Target.OtherTests/testOne\n"
        with self.assertRaisesRegex(ValueError, "events and xUnit"):
            swift_results(inventory, [report, hidden], parallel, stream(swift))

    def test_swift(self):
        inventory = "Target.Suite/one()\nTarget.Suite/two()\n"
        one = '<testcase classname="Target.Suite" name="one()"/>'
        two = '<testcase classname="Target.Suite" name="two()"/>'

        def check(cases, attrs=""):
            report = ET.fromstring(f"<testsuite {attrs}>{cases}</testsuite>")
            return swift_results(inventory, [report], events=stream(inventory))

        self.assertEqual(check(two + one, 'tests="2" skipped="0"'), (0, 2, 2))
        for cases in ("", one, one + one, one + two + two,
                      one + two.replace("/>", "><skipped/></testcase>"),
                      one + two.replace("/>", "><expectedFailure/></testcase>"),
                      one + two.replace("/>", ' status="notrun"/>')):
            with self.subTest(cases=cases), self.assertRaises(ValueError):
                check(cases)
        for attrs in ('tests="3"', 'skipped="1"', 'disabled="1"', 'failures="1"', 'errors="1"'):
            with self.subTest(attrs=attrs), self.assertRaises(ValueError):
                check(one + two, attrs)

    def test_xcode(self):
        plan = {"enabledTests": [{"identifier": "Target/Suite/one()"}], "disabledTests": []}
        inventory = {"values": [plan], "errors": []}
        case = {"nodeType": "Test Case", "name": "one()", "nodeIdentifier": "Suite/one()", "result": "Passed"}
        bundle = {"nodeType": "Unit test bundle", "name": "Target", "children": [case]}
        results = {"testNodes": [bundle]}
        self.assertEqual(xcode_results(inventory, results), (0, 1, 1))
        for result in ("Skipped", "Disabled", "Failed", "Not Run"):
            with self.subTest(result=result), self.assertRaises(ValueError):
                xcode_results(inventory, {"testNodes": [dict(bundle, result=result)]})
        case["children"] = [{"nodeType": "Arguments", "name": "value", "result": "Skipped"}]
        with self.assertRaises(ValueError):
            xcode_results(inventory, results)
        del case["children"]
        with self.assertRaises(ValueError):
            xcode_results(inventory, {"testNodes": []})
        plan["disabledTests"] = [{"identifier": "Target/Suite/two()"}]
        with self.assertRaises(ValueError):
            xcode_results(inventory, results)


if __name__ == "__main__":
    unittest.main()
