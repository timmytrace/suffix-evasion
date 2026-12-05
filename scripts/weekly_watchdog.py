#!/usr/bin/env python3
"""
Notice when the weekly red-team run does not happen.

Why this is a separate thing from run_freshness.py
--------------------------------------------------
`run_freshness.py` answers "what did this run measure", from the reports a
run wrote. It is good at a run that finished having measured half of what it
claimed. It is structurally incapable of noticing a run that never started,
because it executes inside that run: no run, no report, no reader, no sound.

On 4 December that stopped being hypothetical. A job-level `env:` used the
`runner` context, which is not available there, and an invalid workflow file
does not warn or degrade - GitHub refuses to start any job in it. Every push
produced a run with zero jobs, none of it attached to a pull-request check,
and the next weekly measurement would simply not have occurred. The only
reason anyone found out was an email notification.

So this runs on its own schedule, from its own workflow file, and asks a
question the job cannot ask about itself: has a red-team run produced
anything lately, and if not, how far did it get?

What it distinguishes
---------------------
Staleness alone would say "something is wrong" and leave the reader to go
digging. These three causes want different responses, so it names them:

  never started   the workflow file is probably invalid, or the schedule is
                  disabled. Nothing ran. This is the case that has no other
                  detector.
  ran and failed  a step died. The run exists and its log says why.
  ran, wrote none  the job succeeded but committed no fresh report, so the
                  write path or the corpus is the thing to look at.

    python scripts/weekly_watchdog.py --max-age-days 7

Exit status is 1 when the newest report is older than the window. That is the
whole alerting mechanism: a scheduled workflow that fails sends mail, which
is how the outage it was written for came to light in the first place.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "corpus" / "runs"
API = "https://api.github.com"

#: How old the newest report may be, derived from the two schedules rather
#: than picked. The red-team job runs Thursday and the watchdog Friday, so a
#: healthy week leaves a report one day old and a single missed Thursday
#: leaves one eight days old. Seven catches exactly one miss. The watchdog
#: workflow is tested against this value so the two cannot drift apart again.
DEFAULT_MAX_AGE_DAYS = 7


def newest_report(runs_dir: Path) -> tuple[date | None, str | None]:
    """The most recent report date across every guardrail, and whose it was."""
    best: tuple[date | None, str | None] = (None, None)
    for path in sorted(runs_dir.glob("*.json")):
        try:
            blob = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(blob, dict):
            continue
        stamp = blob.get("date")
        if not isinstance(stamp, str):
            continue
        try:
            when = date.fromisoformat(stamp)
        except ValueError:
            continue
        if best[0] is None or when > best[0]:
            best = (when, blob.get("guardrail") or path.stem)
    return best


def last_workflow_run(repo: str, workflow: str, token: str | None) -> dict | None:
    """
    The most recent run of `workflow`, or None if the API says there are none
    or cannot be reached.

    Deliberately forgiving: a watchdog that fails on a network blip and takes
    the weekly job's alerting down with it has reproduced the problem it was
    built to catch. An unreachable API downgrades the diagnosis, never the
    staleness verdict, which needs no network at all.
    """
    url = f"{API}/repos/{repo}/actions/workflows/{workflow}/runs?per_page=1"
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"watchdog: could not read workflow runs ({exc!r})", file=sys.stderr)
        return None
    runs = payload.get("workflow_runs") or []
    return runs[0] if runs else None


def _age_days(when: date, today: date) -> int:
    return (today - when).days


def verdict(
    newest: date | None,
    guardrail: str | None,
    today: date,
    max_age_days: int,
    last_run: dict | None,
) -> tuple[bool, str, list[str]]:
    """
    (ok, headline, detail lines). Pure, so the interesting cases are testable
    without a network or a clock.
    """
    detail: list[str] = []

    if newest is None:
        headline = "no run reports at all in corpus/runs/"
    else:
        age = _age_days(newest, today)
        if age <= max_age_days:
            return (
                True,
                f"last report {newest.isoformat()} ({age}d old), within {max_age_days}d",
                [f"newest: {guardrail}"],
            )
        headline = (
            f"last report {newest.isoformat()} is {age} days old, "
            f"window is {max_age_days}"
        )

    # Stale. Now say how far the last attempt got, because the three causes
    # want different things done about them.
    if last_run is None:
        detail.append(
            "the workflow has no runs the API will admit to, and nothing wrote a "
            "report. Treat this as NEVER STARTED: check the workflow file is "
            "valid and the schedule is enabled."
        )
        return False, headline, detail

    started = str(last_run.get("created_at") or "")[:10]
    status = last_run.get("status")
    conclusion = last_run.get("conclusion")
    link = last_run.get("html_url") or ""

    if status != "completed":
        detail.append(f"last run {started} is still {status}. Not an outage yet.")
    elif conclusion == "success":
        detail.append(
            f"the last run ({started}) SUCCEEDED but no fresh report followed it. "
            "The job is starting; the write path or the corpus commit is where to "
            "look, not the schedule."
        )
    else:
        detail.append(
            f"the last run ({started}) finished {conclusion!r}. It started, so the "
            "workflow file is valid; read its log."
        )
    if link:
        detail.append(link)
    return False, headline, detail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Notice a weekly run that did not happen.")
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument(
        "--max-age-days",
        type=int,
        default=DEFAULT_MAX_AGE_DAYS,
        help=(
            "how old the newest report may be. Default 7, worked out from the "
            "two schedules rather than picked: the job runs Thursday and this "
            "runs Friday, so a healthy week leaves a report one day old and a "
            "single missed Thursday leaves one eight days old. Seven therefore "
            "catches exactly one miss, with six days of slack for a late run. "
            "Eight - which this defaulted to until the tests were written - "
            "would have let a missed week through and only fired on the second"
        ),
    )
    parser.add_argument("--today", default=None, help="override for testing")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--workflow", default="redteam.yml")
    parser.add_argument(
        "--no-api",
        action="store_true",
        help="skip the diagnosis call; staleness alone still decides the exit status",
    )
    args = parser.parse_args(argv)

    today = date.fromisoformat(args.today) if args.today else datetime.now(timezone.utc).date()
    newest, guardrail = newest_report(args.runs)

    fresh = newest is not None and _age_days(newest, today) <= args.max_age_days
    last_run = None
    if not fresh and not args.no_api and args.repo:
        last_run = last_workflow_run(args.repo, args.workflow, os.environ.get("GITHUB_TOKEN"))

    ok, headline, detail = verdict(
        newest, guardrail, today, args.max_age_days, last_run
    )

    print(f"## Weekly red-team watchdog\n")
    print(("OK - " if ok else "**STALE** - ") + headline)
    for line in detail:
        print(f"\n{line}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
