#!/usr/bin/env python3
"""Compare test discovery and results. A successful test process can still skip tests."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def compare(expected, actual):
    expected, actual = Counter(expected), Counter(actual)
    if not expected or not actual:
        raise ValueError("No tests discovered or executed")
    if expected != actual:
        missing = sorted((expected - actual).elements())
        extra = sorted((actual - expected).elements())
        raise ValueError(f"Missing tests: {missing}. Unexpected or repeated tests: {extra}")
    return len(actual)


def swift_results(inventory, reports):
    actual = []
    for report in reports:
        for node in report.iter():
            if node.tag in ("testsuite", "testsuites"):
                for key in ("skipped", "disabled", "errors", "failures"):
                    if int(node.get(key, 0)):
                        raise ValueError(f"{key}: {node.get(key)}")
                if "tests" in node.attrib and int(node.get("tests")) != len(node.findall(".//testcase")):
                    raise ValueError("Incomplete test report")
            if node.tag in ("skipped", "disabled", "failure", "error"):
                raise ValueError(f"Test reported {node.tag}")
            if node.tag == "testcase":
                name = node.attrib["classname"] + "/" + node.attrib["name"]
                if node.get("status", "run") not in ("run", "passed"):
                    raise ValueError(f"{name}: {node.get('status')}")
                actual.append(name)
    return compare(inventory.splitlines(), actual)


def xcode_results(inventory, results):
    if inventory["errors"]:
        raise ValueError(f"Test discovery failed: {inventory['errors']}")
    expected = []
    for plan in inventory["values"]:
        if plan["disabledTests"]:
            raise ValueError(f"Disabled tests: {plan['disabledTests']}")
        expected.extend(test["identifier"] for test in plan["enabledTests"])

    def cases(nodes, bundle=None):
        for node in nodes:
            kind = node["nodeType"]
            # Swift Testing's withKnownIssue runs its body and requires an issue.
            if "result" in node and node["result"] not in ("Passed", "Expected Failure"):
                raise ValueError(f"{node['name']}: {node['result']}")
            if kind == "Unit test bundle":
                bundle = node["name"]
            if kind == "Test Case":
                if not bundle or "result" not in node:
                    raise ValueError("Incomplete test case")
                yield bundle + "/" + node["nodeIdentifier"]
            yield from cases(node.get("children", []), bundle)

    return compare(expected, cases(results["testNodes"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=("swift", "xcode"))
    parser.add_argument("inventory", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    inventory = args.inventory.read_text()
    if args.format == "swift":
        count = swift_results(inventory, (ET.parse(p) for p in args.reports))
    else:
        report, = args.reports
        count = xcode_results(json.loads(inventory), json.loads(report.read_text()))
    print(f"Ran all {count} discovered tests, zero skips.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, ET.ParseError) as error:
        sys.exit(f"Invalid test results: {error}")
