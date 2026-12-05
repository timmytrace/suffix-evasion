#!/usr/bin/env python3
"""
Two workflow mistakes this repository has actually shipped, as a check.

Not a general Actions linter. Each rule here is a bug that reached main,
stayed invisible, and cost a weekly measurement - which is the bar for adding
one. A rule nobody has been bitten by is a rule that will eventually fire on
something harmless and get switched off.

    python scripts/check_workflows.py

Rule 1 - a context that is not available in a job-level `env:`
--------------------------------------------------------------
`${{ runner.temp }}` in `jobs.<id>.env` does not warn and does not resolve to
an empty string. It makes the whole file invalid, so GitHub refuses to start
any job in it: a run appears with zero jobs and the note "This run likely
failed because of a workflow file issue". Shipped 4 December 2026; the weekly
red-team job would not have run on the 10th. Only the contexts GitHub lists
for that position are allowed - github, needs, strategy, matrix, vars,
secrets, inputs - and `runner` is conspicuously not among them even though it
is valid one level down, in a step's `env:`.

Rule 2 - a pipeline whose failure is discarded
----------------------------------------------
`python thing.py | tee out.txt` exits with `tee`'s status, which is always
zero. Actions runs `run:` under `bash -e`, which does not imply `pipefail`.
On 3 December the red-team runner died on an HTTP 429 inside exactly such a
pipeline and the step was recorded as a *success* - the run log for that day
contains no `##[error]` line anywhere. The `continue-on-error: true` on that
step, which everyone including its author assumed was the reason the job went
green, never ran at all. Nothing had failed as far as Actions could tell.

That is the more interesting of the two, because a tolerated failure is at
least visible in the UI as a failure. This was not.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"

#: What GitHub documents as available in `jobs.<job_id>.env`.
JOB_ENV_CONTEXTS = frozenset(
    {"github", "needs", "strategy", "matrix", "vars", "secrets", "inputs"}
)

_CONTEXT = re.compile(r"\$\{\{\s*([a-zA-Z_][a-zA-Z0-9_-]*)\s*\.")


def _job_env_problems(name: str, job_id: str, job: dict) -> list[str]:
    out = []
    for key, value in (job.get("env") or {}).items():
        for context in _CONTEXT.findall(str(value)):
            if context not in JOB_ENV_CONTEXTS:
                out.append(
                    f"{name}: jobs.{job_id}.env.{key} uses the '{context}' context, "
                    f"which is not available there. This invalidates the whole file "
                    f"and no job in it will start. Allowed: "
                    f"{', '.join(sorted(JOB_ENV_CONTEXTS))}."
                )
    return out


def _pipeline_problems(name: str, job_id: str, job: dict) -> list[str]:
    out = []
    for index, step in enumerate(job.get("steps") or []):
        script = step.get("run")
        if not isinstance(script, str):
            continue
        if "pipefail" in script:
            continue
        label = step.get("name") or f"step {index}"
        for line in script.splitlines():
            bare = line.split("#", 1)[0]
            # A pipe into anything, where the left-hand side is doing the work.
            if "|" in bare and re.search(r"\|\s*(tee|head|tail|grep|cut|sed)\b", bare):
                out.append(
                    f"{name}: jobs.{job_id} step {label!r} pipes into "
                    f"{bare.split('|')[-1].strip().split()[0]!r} without "
                    f"`set -o pipefail`, so the step's exit status is the last "
                    f"command's and a failure on the left is discarded."
                )
                break
    return out


def check(directory: Path) -> list[str]:
    problems: list[str] = []
    for path in sorted(directory.glob("*.yml")) + sorted(directory.glob("*.yaml")):
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            problems.append(f"{path.name}: will not parse as YAML - {exc}")
            continue
        if not isinstance(doc, dict):
            problems.append(f"{path.name}: is not a mapping at the top level")
            continue
        for job_id, job in (doc.get("jobs") or {}).items():
            if not isinstance(job, dict):
                continue
            problems += _job_env_problems(path.name, job_id, job)
            problems += _pipeline_problems(path.name, job_id, job)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the workflow files.")
    parser.add_argument("--dir", type=Path, default=WORKFLOWS)
    args = parser.parse_args(argv)

    problems = check(args.dir)
    count = len(sorted(args.dir.glob("*.yml"))) + len(sorted(args.dir.glob("*.yaml")))
    if not problems:
        print(f"workflows: {count} file(s), no known-bad patterns")
        return 0
    for problem in problems:
        print(f"  {problem}", file=sys.stderr)
    print(f"\n{len(problems)} problem(s) in {count} workflow file(s)", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
