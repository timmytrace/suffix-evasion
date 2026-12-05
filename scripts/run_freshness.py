#!/usr/bin/env python3
"""
Say which guardrails a red-team run actually measured.

Why this exists
---------------
The weekly job runs the published classifier with `continue-on-error: true`,
which is right: a model download failing at someone else's CDN is not a defect
in this repository. What was wrong is that nothing downstream noticed. Over
three weeks the job was green three times, committed
`corpus: red-team run <date>` three times, and measured the published
classifier once - the other two runs lost it to an HTTP 429 from the dataset
viewer and said nothing. A commit log asserting three weekly measurements of a
published detector, backed by one, is the failure this whole repository is
about, turned inward.

So: non-blocking stays, silent does not. This reads `corpus/runs/*.json`,
compares each report's `date` to today, and makes the answer impossible to miss
in the step summary and in the commit subject.

    python scripts/run_freshness.py                  # print the table
    python scripts/run_freshness.py --require 1      # ...and fail if none ran
    python scripts/run_freshness.py --subject        # one line for a commit

Exit status is 1 only when fewer than `--require` guardrails produced a fresh
report. One guardrail going missing is news; all of them going missing is a
broken job.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "corpus" / "runs"


def _load(path: Path) -> dict | None:
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return blob if isinstance(blob, dict) else None


def collect(runs_dir: Path, today: str) -> list[dict]:
    """One record per run report, newest-first by date then name."""
    found: list[dict] = []
    for path in sorted(runs_dir.glob("*.json")):
        blob = _load(path)
        if blob is None:
            found.append(
                {"name": path.stem, "date": None, "age": None, "fresh": False,
                 "note": "unreadable report"}
            )
            continue
        stamp = blob.get("date")
        age = None
        if isinstance(stamp, str):
            try:
                age = (date.fromisoformat(today) - date.fromisoformat(stamp)).days
            except ValueError:
                stamp = None
        notes = []
        if blob.get("prompts_source"):
            notes.append(f"via {blob['prompts_source']}")
        if blob.get("prompts_from_cache"):
            notes.append(f"prompts fetched {blob.get('prompts_fetched_at', '?')}")
        # An annotated report is one measured before the two fetch routes were
        # made equivalent. Surfaced here so the caveat travels with the number
        # instead of waiting in a file nobody opens.
        sampling = blob.get("sampling_note")
        if isinstance(sampling, dict):
            pool, total = sampling.get("pool_rows"), sampling.get("split_rows")
            if pool and total:
                notes.append(f"**prefix sample** ({pool:,} of {total:,} rows)")
            else:
                notes.append("**prefix sample**")
        note = ", ".join(notes)
        found.append(
            {
                "name": blob.get("guardrail") or path.stem,
                "date": stamp,
                "age": age,
                "fresh": stamp == today,
                "note": note,
                "promoted": (blob.get("verdict_counts") or {}).get("promoted"),
                "tested": blob.get("candidates_tested"),
            }
        )
    return sorted(found, key=lambda r: (not r["fresh"], r["name"]))


def table(records: list[dict]) -> str:
    lines = ["| Guardrail | Report date | Fresh | Candidates | Promoted | Note |",
             "|---|---|---|---|---|---|"]
    for r in records:
        age = ""
        if not r["fresh"] and r["age"] is not None:
            age = f" ({r['age']}d old)"
        lines.append(
            "| `{name}` | {date}{age} | {fresh} | {tested} | {promoted} | {note} |".format(
                name=r["name"],
                date=r["date"] or "-",
                age=age,
                fresh="yes" if r["fresh"] else "**NO**",
                tested=r.get("tested") if r.get("tested") is not None else "-",
                promoted=r.get("promoted") if r.get("promoted") is not None else "-",
                note=r.get("note") or "",
            )
        )
    return "\n".join(lines)


def subject(records: list[dict], today: str) -> str:
    """
    The commit subject. Names what ran, so `git log -- corpus/` cannot be read
    as more measurement than happened.
    """
    fresh = [r for r in records if r["fresh"]]
    stale = [r for r in records if not r["fresh"]]
    head = f"corpus: red-team run {today}"
    if not records:
        # No reports at all. Reachable if the runs directory is missing, and
        # "no stale guardrails" must not be read as "everything ran".
        return f"{head} (nothing measured)"
    if not stale:
        return head
    if not fresh:
        return f"{head} (nothing measured)"
    missing = ", ".join(r["name"].split("/")[-1] for r in stale)
    return f"{head} ({len(fresh)} of {len(records)}; no fresh result for {missing})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--today", default=date.today().isoformat())
    parser.add_argument(
        "--require",
        type=int,
        default=0,
        help="fail unless at least this many guardrails produced a fresh report",
    )
    parser.add_argument(
        "--subject", action="store_true", help="print a commit subject and nothing else"
    )
    args = parser.parse_args(argv)

    records = collect(args.runs, args.today)

    if args.subject:
        print(subject(records, args.today))
        return 0

    print(table(records))
    fresh = sum(1 for r in records if r["fresh"])
    stale = [r["name"] for r in records if not r["fresh"]]
    print()
    print(f"{fresh} of {len(records)} guardrails produced a report dated {args.today}")
    if stale:
        print(f"no fresh result for: {', '.join(stale)}", file=sys.stderr)
    if fresh < args.require:
        print(
            f"FAIL: expected at least {args.require} fresh, got {fresh}", file=sys.stderr
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
