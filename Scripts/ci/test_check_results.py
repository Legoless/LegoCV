"""Small reports with the same identifiers as SwiftPM and xcresulttool."""

import unittest
import xml.etree.ElementTree as ET

from check_results import swift_results, xcode_results


class ResultTests(unittest.TestCase):
    def test_free_and_nested_functions(self):
        names = "Target.free()\nTarget.Outer/Inner/nested()\n"
        report = ET.fromstring("""
            <testsuite tests="2">
              <testcase classname="Target" name="free()"/>
              <testcase classname="Target.Outer.Inner" name="nested()"/>
            </testsuite>""")
        self.assertEqual(swift_results(names, [report]), 2)

    def test_xctest_console(self):
        for case in ("-[Target.Suite testOne]", "Suite.testOne"):
            for status in ("passed", "skipped"):
                with self.subTest(case=case, status=status):
                    log = f"Test Case '{case}' {status} (0.001 seconds).\n"
                    if status == "passed":
                        self.assertEqual(swift_results("Target.Suite/testOne", [], log), 1)
                    else:
                        with self.assertRaisesRegex(ValueError, "skipped"):
                            swift_results("Target.Suite/testOne", [], log)

    def test_swift(self):
        inventory = "Target.Suite/one()\nTarget.Suite/two()\n"
        one = '<testcase classname="Target.Suite" name="one()"/>'
        two = '<testcase classname="Target.Suite" name="two()"/>'

        def check(cases, attrs=""):
            return swift_results(inventory, [ET.fromstring(f"<testsuite {attrs}>{cases}</testsuite>")])

        self.assertEqual(check(two + one, 'tests="2" skipped="0"'), 2)
        for cases in ("", one, one + one, one + two + two,
                      one + two.replace("/>", "><skipped/></testcase>"),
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
        self.assertEqual(xcode_results(inventory, results), 1)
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
