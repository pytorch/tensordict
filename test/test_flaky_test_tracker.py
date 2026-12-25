# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from pathlib import Path

_SCRIPT_PATH = (
    Path(__file__).parents[1] / ".github" / "scripts" / "analyze_flaky_tests.py"
)
_SPEC = importlib.util.spec_from_file_location("analyze_flaky_tests", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
analyze_flaky_tests = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(analyze_flaky_tests)


def test_flaky_detection_requires_same_revision_and_environment_evidence():
    tests = []
    for nodeid, outcome, run_id, date, sha, artifact, xml_file in [
        (
            "test_mod.py::test_regression",
            "failed",
            1,
            "2026-08-25T10:00:00Z",
            "regression",
            "test-results-cpu-3.10",
            "junit-tests.xml",
        ),
        (
            "test_mod.py::test_regression",
            "failed",
            2,
            "2026-08-25T11:00:00Z",
            "regression",
            "test-results-cpu-3.10",
            "junit-tests.xml",
        ),
        (
            "test_mod.py::test_regression",
            "passed",
            3,
            "2026-08-26T10:00:00Z",
            "fixed",
            "test-results-cpu-3.10",
            "junit-tests.xml",
        ),
        (
            "test_mod.py::test_environment_specific",
            "failed",
            4,
            "2026-08-26T10:00:00Z",
            "same-sha",
            "test-results-cpu-3.10",
            "junit-tests.xml",
        ),
        (
            "test_mod.py::test_environment_specific",
            "passed",
            4,
            "2026-08-26T10:00:00Z",
            "same-sha",
            "test-results-gpu-3.10",
            "junit-tests.xml",
        ),
        (
            "test_mod.py::test_confirmed[param]",
            "failed",
            5,
            "2026-08-26T10:00:00Z",
            "flaky-sha",
            "test-results-cpu-3.10",
            "junit-tests.xml",
        ),
        (
            "test_mod.py::test_confirmed[param]",
            "passed",
            5,
            "2026-08-26T10:05:00Z",
            "flaky-sha",
            "test-results-cpu-3.10",
            "junit-tests-rerun.xml",
        ),
        (
            "test_mod.py::test_stale",
            "failed",
            6,
            "2026-07-01T10:00:00Z",
            "stale-sha",
            "test-results-cpu-3.10",
            "junit-tests.xml",
        ),
        (
            "test_mod.py::test_stale",
            "passed",
            6,
            "2026-07-01T10:05:00Z",
            "stale-sha",
            "test-results-cpu-3.10",
            "junit-tests-rerun.xml",
        ),
    ]:
        tests.append(
            {
                "nodeid": nodeid,
                "outcome": outcome,
                "duration": 0.1,
                "_run_id": run_id,
                "_run_date": date,
                "_commit_sha": sha,
                "_workflow": "test-linux.yml",
                "_artifact": artifact,
                "_xml_file": xml_file,
            }
        )

    stats = analyze_flaky_tests.aggregate_test_stats(tests)
    flaky_tests = analyze_flaky_tests.identify_flaky_tests(
        stats, now=datetime(2026, 8, 27, tzinfo=timezone.utc)
    )

    assert [test["nodeid"] for test in flaky_tests] == [
        "test_mod.py::test_confirmed[param]"
    ]
    assert flaky_tests[0]["environments"] == ["test-linux.yml / test-results-cpu-3.10"]
    assert flaky_tests[0]["confirmed_revisions"] == [
        {
            "sha": "flaky-sha",
            "date": "2026-08-26T10:00:00+00:00",
            "environment": "test-linux.yml / test-results-cpu-3.10",
            "run_ids": [5],
        }
    ]


def test_collected_results_share_their_records(monkeypatch):
    # 30 runs have 30 million results: with a record for each one, the runner
    # had no memory left
    runs = [
        {
            "id": run_id,
            "created_at": "2026-08-26T10:00:00Z",
            "head_sha": f"sha{run_id}",
            "conclusion": "failure",
        }
        for run_id in (1, 2)
    ]

    def download(repo, run_id, pattern, dest):
        artifact = Path(dest) / "test-results-cpu-3.10"
        artifact.mkdir()
        (artifact / "junit-tests.xml").write_text(
            '<testsuite><testcase classname="test_mod" name="a" />'
            '<testcase classname="test_mod" name="b" />'
            '<testcase classname="test_mod" name="c"><failure /></testcase>'
            "</testsuite>"
        )
        return True

    monkeypatch.setattr(analyze_flaky_tests, "list_workflow_runs", lambda *args: runs)
    monkeypatch.setattr(analyze_flaky_tests, "gh_run_download", download)
    stats, metadata = analyze_flaky_tests.collect_test_data(
        "pytorch/tensordict", "test-linux.yml", 2
    )

    assert list(metadata) == [1, 2]
    a, b, c = stats.values()
    assert [a["passed"], b["passed"], c["failed"]] == [2, 2, 2]
    assert [attempt["run_id"] for attempt in a["attempts"]] == [1, 2]
    assert all(x is y for x, y in zip(a["attempts"], b["attempts"]))
    assert [attempt["outcome"] for attempt in c["attempts"]] == ["failed", "failed"]


def test_report_counts_families_and_changes_from_previous_report(tmp_path):
    tests = []
    for parameter, run_id in [("first", 1), ("second", 2)]:
        for outcome, xml_file in [
            ("failed", "junit-tests.xml"),
            ("passed", "junit-tests-rerun.xml"),
        ]:
            tests.append(
                {
                    "nodeid": f"test_mod.py::test_current[{parameter}]",
                    "outcome": outcome,
                    "duration": 0.1,
                    "_run_id": run_id,
                    "_run_date": "2026-08-26T10:00:00Z",
                    "_commit_sha": "flaky-sha",
                    "_workflow": "test-linux.yml",
                    "_artifact": "test-results-cpu-3.10",
                    "_xml_file": xml_file,
                }
            )

    stats = analyze_flaky_tests.aggregate_test_stats(tests)
    flaky_tests = analyze_flaky_tests.identify_flaky_tests(
        stats, now=datetime(2026, 8, 27, tzinfo=timezone.utc)
    )
    report = analyze_flaky_tests.generate_json_report(
        flaky_tests,
        stats,
        {
            1: {
                "date": "2026-08-26T10:00:00Z",
                "sha": "flaky-sha",
                "conclusion": "failure",
            }
        },
        tmp_path / "flaky-tests.json",
        "pytorch/tensordict",
        previous_report={
            "flaky_tests": [{"nodeid": "test_mod.py::test_resolved[param]"}]
        },
        now=datetime(2026, 8, 27, tzinfo=timezone.utc),
    )

    assert report["summary"] == {
        "total_tests": 2,
        "flaky_count": 1,
        "flaky_case_count": 2,
        "new_flaky_count": 1,
        "resolved_count": 1,
    }
    assert report["resolved_test_families"] == ["test_mod.py::test_resolved"]
    assert all(test["is_new"] for test in report["flaky_tests"])


def test_rerunfailures_attempts_count_as_failures(tmp_path):
    # The shape pytest-rerunfailures 16.7 writes with pytest 9.1.1: one
    # <testcase> per attempt, with only the last one holding the outcome.
    xml_path = tmp_path / "junit-tests.xml"
    xml_path.write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests">'
        '<testsuite name="pytest" errors="0" failures="1" skipped="0" tests="3">'
        '<testcase classname="test.test_mod" name="test_flaky" time="0.002" />'
        '<testcase classname="test.test_mod" name="test_flaky" time="0.003" />'
        '<testcase classname="test.test_mod" name="test_flaky" time="0.001" />'
        '<testcase classname="test.test_mod" name="test_ok" time="0.000" />'
        '<testcase classname="test.test_mod" name="test_broken" time="0.001" />'
        '<testcase classname="test.test_mod" name="test_broken" time="0.001">'
        '<failure message="assert False">AssertionError</failure></testcase>'
        "</testsuite></testsuites>",
        encoding="utf-8",
    )

    tests = analyze_flaky_tests.parse_junit_xml(xml_path)

    assert [(test["nodeid"], test["outcome"]) for test in tests] == [
        ("test.test_mod::test_flaky", "failed"),
        ("test.test_mod::test_flaky", "failed"),
        ("test.test_mod::test_flaky", "passed"),
        ("test.test_mod::test_ok", "passed"),
        ("test.test_mod::test_broken", "failed"),
        ("test.test_mod::test_broken", "failed"),
    ]

    for test in tests:
        test.update(
            {
                "_run_id": 1,
                "_run_date": "2026-08-26T10:00:00Z",
                "_commit_sha": "sha",
                "_workflow": "test-linux.yml",
                "_artifact": "test-results-cpu-3.10",
                "_xml_file": xml_path.name,
            }
        )
    stats = analyze_flaky_tests.aggregate_test_stats(tests)
    flaky_tests = analyze_flaky_tests.identify_flaky_tests(
        stats, now=datetime(2026, 8, 27, tzinfo=timezone.utc)
    )
    assert [test["nodeid"] for test in flaky_tests] == ["test.test_mod::test_flaky"]
