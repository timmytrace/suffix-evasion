"""
The watchdog, and the workflow linter that keeps it honest.

The gap these close: `run_freshness.py` reports on runs that happened, from
the files a run wrote. A run that never starts writes nothing, and every step
that would have complained lives inside it. On 4 December an invalid `env:`
context made the red-team workflow unstartable and the only evidence was a
run with zero jobs, attached to no pull-request check.

So the interesting tests here are the ones where *nothing happened*.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import check_workflows  # noqa: E402
import weekly_watchdog  # noqa: E402

TODAY = date(2026, 12, 11)


def _report(path: Path, guardrail: str, stamp: str) -> None:
    path.write_text(
        json.dumps({"guardrail": guardrail, "date": stamp}), encoding="utf-8"
    )


@pytest.fixture
def runs(tmp_path):
    d = tmp_path / "runs"
    d.mkdir()
    return d


# --- the case with no other detector --------------------------------------


def test_nothing_ran_and_nothing_was_written_reads_as_never_started(runs):
    """
    The 4 December outage exactly: the workflow could not start, so there is
    no run and no report. Staleness alone would say "something is wrong"; the
    point of this check is that it names which something.
    """
    _report(runs / "a.json", "heuristic-reference", "2026-12-03")

    newest, who = weekly_watchdog.newest_report(runs)
    ok, headline, detail = weekly_watchdog.verdict(newest, who, TODAY, 7, None)

    assert ok is False
    assert "8 days old" in headline
    assert "NEVER STARTED" in " ".join(detail)
    assert "workflow file is valid" in " ".join(detail)


def test_a_run_that_started_and_failed_is_not_reported_as_never_started(runs):
    """A different cause wants a different response: read the log, not the
    workflow file."""
    _report(runs / "a.json", "heuristic-reference", "2026-12-03")
    last = {
        "status": "completed",
        "conclusion": "failure",
        "created_at": "2026-12-10T06:10:00Z",
        "html_url": "https://example.invalid/run/1",
    }

    ok, _, detail = weekly_watchdog.verdict(
        *weekly_watchdog.newest_report(runs), TODAY, 7, last
    )
    joined = " ".join(detail)

    assert ok is False
    assert "NEVER STARTED" not in joined
    assert "'failure'" in joined and "read its log" in joined


def test_a_run_that_succeeded_but_wrote_nothing_points_at_the_write_path(runs):
    """
    The third cause, and the least obvious. The job is starting and passing,
    and still no fresh measurement is landing.
    """
    _report(runs / "a.json", "heuristic-reference", "2026-12-03")
    last = {
        "status": "completed",
        "conclusion": "success",
        "created_at": "2026-12-10T06:10:00Z",
    }

    ok, _, detail = weekly_watchdog.verdict(
        *weekly_watchdog.newest_report(runs), TODAY, 7, last
    )
    joined = " ".join(detail)

    assert ok is False
    assert "SUCCEEDED but no fresh report" in joined
    assert "not the schedule" in joined


def test_no_reports_at_all_is_stale(runs):
    ok, headline, detail = weekly_watchdog.verdict(None, None, TODAY, 7, None)

    assert ok is False
    assert "no run reports at all" in headline
    assert "NEVER STARTED" in " ".join(detail)


# --- not crying wolf ------------------------------------------------------


def test_a_healthy_week_is_quiet(runs):
    """
    The job runs Thursday and this runs Friday, so a healthy week leaves a
    report one day old. Seven days is the far edge of still-acceptable: a run
    that slipped but happened. Eight is a missed week, and that is the line.
    """
    _report(runs / "a.json", "heuristic-reference", "2026-12-04")

    ok, headline, _ = weekly_watchdog.verdict(
        *weekly_watchdog.newest_report(runs), TODAY, 7, None
    )

    assert ok is True
    assert "within 7d" in headline


@pytest.mark.parametrize(
    "stamp,expected", [("2026-12-03", False), ("2026-12-04", True)]
)
def test_the_window_boundary(runs, stamp, expected):
    _report(runs / "a.json", "heuristic-reference", stamp)

    ok, _, _ = weekly_watchdog.verdict(
        *weekly_watchdog.newest_report(runs), TODAY, 7, None
    )

    assert ok is expected


def test_a_run_still_in_progress_is_not_an_outage(runs):
    _report(runs / "a.json", "heuristic-reference", "2026-12-03")
    last = {"status": "in_progress", "conclusion": None, "created_at": "2026-12-11T06:10:00Z"}

    _, _, detail = weekly_watchdog.verdict(
        *weekly_watchdog.newest_report(runs), TODAY, 7, last
    )

    assert "Not an outage yet" in " ".join(detail)


def test_the_newest_report_across_guardrails_wins(runs):
    """One guardrail going quiet is run_freshness's job. This one only asks
    whether anything at all is still happening."""
    _report(runs / "a.json", "old-one", "2026-11-01")
    _report(runs / "b.json", "recent-one", "2026-12-09")

    newest, who = weekly_watchdog.newest_report(runs)

    assert (newest, who) == (date(2026, 12, 9), "recent-one")


def test_unreadable_reports_do_not_stop_the_check(runs):
    (runs / "broken.json").write_text("not json", encoding="utf-8")
    _report(runs / "good.json", "heuristic-reference", "2026-12-09")

    assert weekly_watchdog.newest_report(runs)[0] == date(2026, 12, 9)


def test_the_exit_status_is_the_alert(runs):
    """The whole notification mechanism is a scheduled workflow going red."""
    _report(runs / "a.json", "heuristic-reference", "2026-10-01")

    code = weekly_watchdog.main(
        ["--runs", str(runs), "--today", TODAY.isoformat(), "--no-api"]
    )

    assert code == 1
    _report(runs / "a.json", "heuristic-reference", "2026-12-09")
    assert (
        weekly_watchdog.main(
            ["--runs", str(runs), "--today", TODAY.isoformat(), "--no-api"]
        )
        == 0
    )


# --- the linter, against the bugs that actually shipped -------------------


def _workflow(directory: Path, body: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "w.yml"
    path.write_text(body, encoding="utf-8")
    return path


def test_it_catches_a_context_that_invalidates_the_file(tmp_path):
    """The 4 December bug, verbatim."""
    _workflow(
        tmp_path,
        "name: x\non: push\njobs:\n  j:\n    runs-on: ubuntu-latest\n"
        "    env:\n      P: ${{ runner.temp }}/a.json\n"
        "    steps:\n      - run: echo hi\n",
    )

    problems = check_workflows.check(tmp_path)

    assert len(problems) == 1
    assert "'runner' context" in problems[0]
    assert "no job in it will start" in problems[0]


def test_github_context_in_a_job_env_is_fine(tmp_path):
    _workflow(
        tmp_path,
        "name: x\non: push\njobs:\n  j:\n    runs-on: ubuntu-latest\n"
        "    env:\n      P: ${{ github.workspace }}/a.json\n"
        "    steps:\n      - run: echo hi\n",
    )

    assert check_workflows.check(tmp_path) == []


def test_it_catches_a_pipeline_that_discards_the_failure(tmp_path):
    """The 3 December bug: the step was recorded as a success."""
    _workflow(
        tmp_path,
        "name: x\non: push\njobs:\n  j:\n    runs-on: ubuntu-latest\n"
        "    steps:\n      - name: Measure\n        run: |\n"
        "          python runner.py | tee out.txt\n",
    )

    problems = check_workflows.check(tmp_path)

    assert len(problems) == 1
    assert "pipefail" in problems[0]
    assert "discarded" in problems[0]


def test_pipefail_satisfies_it(tmp_path):
    _workflow(
        tmp_path,
        "name: x\non: push\njobs:\n  j:\n    runs-on: ubuntu-latest\n"
        "    steps:\n      - name: Measure\n        run: |\n"
        "          set -o pipefail\n          python runner.py | tee out.txt\n",
    )

    assert check_workflows.check(tmp_path) == []


def test_a_redirect_is_not_a_pipeline(tmp_path):
    """`{ ... } >> file` keeps the exit status of the last command inside the
    braces. Flagging it would be noise, and noise is how a check gets muted."""
    _workflow(
        tmp_path,
        "name: x\non: push\njobs:\n  j:\n    runs-on: ubuntu-latest\n"
        "    steps:\n      - name: Summary\n        run: |\n"
        '          {\n            python freshness.py\n          } >> "$OUT"\n',
    )

    assert check_workflows.check(tmp_path) == []


def test_unparseable_yaml_is_reported_not_raised(tmp_path):
    _workflow(tmp_path, "name: x\n  bad: [indent\n")

    problems = check_workflows.check(tmp_path)

    assert len(problems) == 1
    assert "will not parse" in problems[0]


def test_the_watchdog_workflow_does_not_weaken_the_window():
    """
    The script's default was corrected from 8 to 7 and the workflow went on
    passing `--max-age-days 8`, so the live check still could not see a missed
    week. The reasoning lived in the script and the number that mattered lived
    in YAML, which is exactly the kind of gap nothing was watching.
    """
    import re

    import yaml

    doc = yaml.safe_load(
        (SCRIPTS.parent / ".github" / "workflows" / "watchdog.yml").read_text(
            encoding="utf-8"
        )
    )
    default = weekly_watchdog.DEFAULT_MAX_AGE_DAYS

    passed = [
        int(m)
        for step in doc["jobs"]["freshness"]["steps"]
        for m in re.findall(r"--max-age-days\s+(\d+)", str(step.get("run") or ""))
    ]

    assert passed, "the workflow no longer passes a window; is it still checking?"
    for value in passed:
        assert value <= default, (
            f"the workflow passes --max-age-days {value}, which is looser than "
            f"the {default}-day window the script argues for. A missed week "
            f"would not be reported."
        )


def test_the_repositorys_own_workflows_pass():
    """The check that would have failed this pull request's first commit."""
    assert check_workflows.check(SCRIPTS.parent / ".github" / "workflows") == []
