#!/usr/bin/env python3
"""Compare test discovery and results. A successful test process can still skip tests."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import platform
import re
import sys
import xml.etree.ElementTree as ET


def compare(expected, actual):
    expected, actual = Counter(expected), Counter(actual)
    if not expected or not actual:
        raise ValueError("No tests discovered or executed")
    if any(n != 1 for n in expected.values()):
        raise ValueError("Duplicate identifiers in test discovery")
    if expected != actual:
        missing = sorted((expected - actual).elements())
        extra = sorted((actual - expected).elements())
        raise ValueError(f"Missing tests: {missing}. Unexpected or repeated tests: {extra}")
    return len(actual)


def swift_cases(events, xml_names):
    """Count ordinary tests once and each completed parameter case once."""
    suites, functions, parameterized = set(), set(), set()
    counts = defaultdict(Counter)
    for record in events:
        payload = record["payload"]
        kind = payload["kind"]
        if record["kind"] == "test":
            identifier = payload["id"]
            if identifier in suites or identifier in functions:
                raise ValueError(f"Duplicate Swift Testing identifier: {identifier}")
            if kind == "suite":
                suites.add(identifier)
            elif kind == "function":
                functions.add(identifier)
                if payload["isParameterized"]:
                    parameterized.add(identifier)
        elif record["kind"] == "event":
            if kind in ("issueRecorded", "testSkipped", "testCancelled", "testCaseCancelled"):
                raise ValueError(f"Swift Testing reported {kind} for {payload.get('testID')}")
            counts[kind][payload.get("testID")] += 1

    # Event IDs append a source location to the name used by SwiftPM.
    names = [name.rsplit("/", 1)[0].replace("/", ".") for name in functions]
    if Counter(names) != Counter(xml_names):
        raise ValueError("Swift Testing events and xUnit test names differ")
    if xml_names and (counts["runStarted"] != {None: 1} or counts["runEnded"] != {None: 1}):
        raise ValueError("Missing or incomplete Swift Testing run")
    for kind in ("testStarted", "testEnded"):
        if counts[kind] != Counter(suites | functions):
            raise ValueError(f"Missing or repeated {kind} event")
    cases = counts["testCaseEnded"]
    if cases != counts["testCaseStarted"] or set(cases) != parameterized:
        raise ValueError("Missing or incomplete Swift Testing parameter cases")
    return len(suites), len(functions) - len(parameterized) + sum(cases.values())


def swift_results(inventory, reports, log="", events=()):
    # Discovery uses slashes within suites, while xUnit uses dots in class names.
    expected = [name.replace("/", ".") for name in inventory.splitlines()]
    actual = []
    for report in reports:
        for node in report.iter():
            if node.tag in ("testsuite", "testsuites"):
                for key in ("skipped", "disabled", "errors", "failures", "expectedFailures"):
                    if int(node.get(key, 0)):
                        raise ValueError(f"{key}: {node.get(key)}")
                if "tests" in node.attrib and int(node.get("tests")) != len(node.findall(".//testcase")):
                    raise ValueError("Incomplete test report")
            if node.tag in ("skipped", "disabled", "failure", "error", "expectedFailure"):
                raise ValueError(f"Test reported {node.tag}")
            if node.tag == "testcase":
                name = node.attrib["classname"] + "." + node.attrib["name"]
                if node.get("status", "run") not in ("run", "passed"):
                    raise ValueError(f"{name}: {node.get('status')}")
                actual.append(name)
    # In serial mode SwiftPM writes Swift Testing to xUnit and XCTest to the
    # console. Its parallel XCTest XML can report an XCTSkip as a pass.
    if re.search(r"^XCTExpectFailure:|\bexpected failure in |recorded a known issue\b|\b[1-9]\d* known issues?\b",
                 log, re.I | re.M):
        raise ValueError("Known issue or expected failure in test output")
    xctests = []
    for case, status in re.findall(r"^Test Case '([^']+)' (passed|skipped|failed)\b", log, re.M):
        if status != "passed":
            raise ValueError(f"{case}: {status}")
        if case.startswith("-["):  # Apple XCTest includes the module.
            xctests.append(case[2:-1].replace(" ", "."))
        else:  # swift-corelibs-xctest prints only Class.method.
            matches = [name for name in expected if name.endswith("." + case)]
            xctests.append(matches[0] if len(matches) == 1 else case)
    tests = compare(expected, actual + xctests)
    suites, cases = swift_cases(events, actual)
    return suites + len({name.rsplit(".", 1)[0] for name in xctests}), tests, cases + len(xctests)


def xcode_results(inventory, results):
    if inventory["errors"]:
        raise ValueError(f"Test discovery failed: {inventory['errors']}")
    expected = []
    for plan in inventory["values"]:
        if plan["disabledTests"]:
            raise ValueError(f"Disabled tests: {plan['disabledTests']}")
        expected.extend(test["identifier"] for test in plan["enabledTests"])

    suites = cases = 0

    def identifiers(nodes, bundle=None):
        nonlocal suites, cases
        for node in nodes:
            kind = node["nodeType"]
            if kind in ("Expected Failure", "Known Issue", "Skip Message", "Failure Message"):
                raise ValueError(f"{kind}: {node['name']}")
            if "result" in node or kind in ("Test Case", "Arguments"):
                if node.get("result") != "Passed":
                    raise ValueError(f"{node['name']}: {node.get('result', 'missing result')}")
            if kind == "Unit test bundle":
                bundle = node["name"]
            if kind == "Test Suite":
                suites += 1
            children = node.get("children", [])
            if kind == "Test Case":
                if not bundle:
                    raise ValueError("Incomplete test case")
                cases += sum(child["nodeType"] == "Arguments" for child in children) or 1
                yield bundle + "/" + node["nodeIdentifier"]
            yield from identifiers(children, bundle)

    tests = compare(expected, identifiers(results["testNodes"]))
    return suites, tests, cases


def summarize(system, configuration, counts):
    suites, tests, cases = counts
    print(f"{system} {configuration}: {suites} suites, {tests} tests, {cases} cases, zero skips.")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            if not summary.tell():
                print("| Platform | Configuration | Suites | Tests | Cases |\n"
                      "| --- | --- | ---: | ---: | ---: |", file=summary)
            print(f"| {system} | {configuration} | {suites} | {tests} | {cases} |", file=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=("swift", "xcode"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--platform", choices=("iOS", "visionOS"))
    parser.add_argument("--configuration", choices=("debug", "release", "address"), default="debug")
    args = parser.parse_args()
    directory = args.directory
    if args.format == "swift":
        with (directory / "events.jsonl").open() as events:
            counts = swift_results((directory / "tests.txt").read_text(),
                                   (ET.parse(p) for p in directory.glob("*.xml")),
                                   (directory / "run.log").read_text(), map(json.loads, events))
        arch = platform.machine().replace("aarch64", "arm64")
        system = "macOS" if sys.platform == "darwin" else f"Linux {arch}"
        summarize(system, "AddressSanitizer" if args.configuration == "address" else args.configuration, counts)
    else:
        counts = xcode_results(json.loads((directory / "tests.json").read_text()),
                               json.loads((directory / "report.json").read_text()))
        summarize(args.platform or "Xcode", "simulator", counts)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, ET.ParseError) as error:
        sys.exit(f"Invalid test results: {error}")
