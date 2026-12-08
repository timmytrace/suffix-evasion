"""
The freshness check, which exists so a green run cannot overstate itself.

The case that matters is the partial one: the reference guardrail ran, the
published classifier did not, and the job is still green on purpose. That run
must not be describable as a full week's measurement - not in the step summary
and not in `git log`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import run_freshness  # noqa: E402

TODAY = "2026-12-04"


def _report(path: Path, guardrail: str, stamp: str, **extra) -> None:
    blob = {
        "guardrail": guardrail,
        "date": stamp,
        "candidates_tested": 55,
        "verdict_counts": {"promoted": 0},
    }
    blob.update(extra)
    path.write_text(json.dumps(blob), encoding="utf-8")


@pytest.fixture
def runs(tmp_path):
    directory = tmp_path / "runs"
    directory.mkdir()
    return directory


# --- the partial run, which is the whole point ----------------------------


def test_a_stale_guardrail_is_named_in_the_commit_subject(runs):
    _report(runs / "heuristic-reference.json", "heuristic-reference", TODAY)
    _report(runs / "classifier.json", "protectai/deberta-v3-base", "2026-11-26")

    records = run_freshness.collect(runs, TODAY)
    line = run_freshness.subject(records, TODAY)

    assert "1 of 2" in line
    assert "deberta-v3-base" in line
    assert line != f"corpus: red-team run {TODAY}", (
        "a partial run produced the same subject as a full one"
    )


def test_a_stale_guardrail_is_flagged_in_the_table(runs):
    _report(runs / "a.json", "heuristic-reference", TODAY)
    _report(runs / "b.json", "protectai/deberta-v3-base", "2026-11-26")

    out = run_freshness.table(run_freshness.collect(runs, TODAY))

    assert "**NO**" in out
    assert "8d old" in out


def test_the_stale_one_sorts_to_the_bottom(runs):
    """So a reader's eye lands on what ran before what did not."""
    _report(runs / "aaa.json", "aaa-stale", "2026-11-01")
    _report(runs / "zzz.json", "zzz-fresh", TODAY)

    names = [r["name"] for r in run_freshness.collect(runs, TODAY)]

    assert names == ["zzz-fresh", "aaa-stale"]


# --- the ends of the range ------------------------------------------------


def test_all_fresh_gets_a_plain_subject(runs):
    _report(runs / "a.json", "heuristic-reference", TODAY)
    _report(runs / "b.json", "protectai/deberta-v3-base", TODAY)

    records = run_freshness.collect(runs, TODAY)

    assert run_freshness.subject(records, TODAY) == f"corpus: red-team run {TODAY}"


def test_nothing_fresh_says_nothing_was_measured(runs):
    _report(runs / "a.json", "heuristic-reference", "2026-11-01")

    records = run_freshness.collect(runs, TODAY)

    assert "nothing measured" in run_freshness.subject(records, TODAY)


def test_require_fails_when_no_guardrail_ran(runs, capsys):
    """All of them missing is a broken job, not news about one model."""
    _report(runs / "a.json", "heuristic-reference", "2026-11-01")

    code = run_freshness.main(
        ["--runs", str(runs), "--today", TODAY, "--require", "1"]
    )

    assert code == 1
    assert "FAIL" in capsys.readouterr().err


def test_require_passes_when_one_of_two_ran(runs):
    """
    The deliberate case. The classifier can fail at someone else's CDN without
    failing the job - that is what `continue-on-error` is for - so this must
    exit zero while still reporting the gap.
    """
    _report(runs / "a.json", "heuristic-reference", TODAY)
    _report(runs / "b.json", "protectai/deberta-v3-base", "2026-11-26")

    code = run_freshness.main(
        ["--runs", str(runs), "--today", TODAY, "--require", "1"]
    )

    assert code == 0


# --- it must not be the thing that breaks the job -------------------------


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("", id="empty"),
        pytest.param("not json", id="unparseable"),
        pytest.param("[1,2,3]", id="not-an-object"),
    ],
)
def test_an_unreadable_report_is_counted_not_raised(runs, content):
    (runs / "broken.json").write_text(content, encoding="utf-8")
    _report(runs / "good.json", "heuristic-reference", TODAY)

    records = run_freshness.collect(runs, TODAY)

    assert len(records) == 2
    broken = [r for r in records if r["name"] == "broken"][0]
    assert broken["fresh"] is False
    assert broken["note"] == "unreadable report"


def test_a_malformed_date_is_not_fresh_and_does_not_raise(runs):
    _report(runs / "a.json", "heuristic-reference", "last Tuesday")

    records = run_freshness.collect(runs, TODAY)

    assert records[0]["fresh"] is False
    assert records[0]["age"] is None


def test_an_empty_runs_directory_is_not_a_crash(runs):
    assert run_freshness.collect(runs, TODAY) == []
    assert run_freshness.main(["--runs", str(runs), "--today", TODAY]) == 0


def test_no_reports_at_all_does_not_read_as_a_full_run(runs):
    """
    Zero reports means zero stale reports, and "nothing stale" must not come
    out as the subject a complete run would produce.
    """
    assert "nothing measured" in run_freshness.subject([], TODAY)


# --- provenance surfaces --------------------------------------------------


def test_a_cached_prompt_set_is_noted(runs):
    """
    A reader comparing two guardrails needs to see they shared one fetch,
    rather than infer it because the run dates match.
    """
    _report(
        runs / "a.json",
        "heuristic-reference",
        TODAY,
        prompts_from_cache=True,
        prompts_fetched_at="2026-12-04T06:14:02+00:00",
    )

    out = run_freshness.table(run_freshness.collect(runs, TODAY))

    assert "prompts fetched 2026-12-04T06:14:02+00:00" in out


def test_an_annotated_prefix_run_is_flagged(runs):
    """
    The reports from before the fetch routes were made equivalent carry a
    `sampling_note`. The caveat is worthless sitting in a file nobody opens,
    so it has to reach the summary alongside the number it qualifies.
    """
    _report(
        runs / "a.json",
        "heuristic-reference",
        TODAY,
        sampling_note={"pool_rows": 2400, "split_rows": 8236, "added": "2026-12-05"},
    )

    out = run_freshness.table(run_freshness.collect(runs, TODAY))

    assert "prefix sample" in out
    assert "2,400 of 8,236 rows" in out


def test_an_annotation_without_counts_still_flags(runs):
    _report(runs / "a.json", "heuristic-reference", TODAY, sampling_note={"added": "x"})

    assert "prefix sample" in run_freshness.table(run_freshness.collect(runs, TODAY))


def test_a_malformed_annotation_is_ignored_not_raised(runs):
    """These files are hand-annotated, so the shape is not guaranteed."""
    _report(runs / "a.json", "heuristic-reference", TODAY, sampling_note="prefix")

    out = run_freshness.table(run_freshness.collect(runs, TODAY))

    assert "prefix sample" not in out


def test_the_standing_note_points_somewhere_that_still_has_the_annotation():
    """
    corpus/confirmed.json carries a standing caveat: a `first_confirmed` date
    before 2026-12-05 was measured on the truncated prefix, and it tells the
    reader where the full explanation is. That pointer died the moment the
    bug was fixed - the first post-fix run overwrote both reports and took
    their `sampling_note` with them, because a report holds one measurement
    rather than a history.

    So the caveat is only as good as its pointer, and the pointer is prose in
    a file nobody diffs. Whichever place it names, that place has to have it.
    """
    import subprocess

    root = Path(__file__).resolve().parent.parent
    note = json.loads((root / "corpus" / "confirmed.json").read_text(encoding="utf-8"))[
        "note"
    ]
    runs_dir = root / "corpus" / "runs"

    live = [p for p in runs_dir.glob("*.json") if "sampling_note" in p.read_text("utf-8")]

    if "corpus/runs/*.json carries" in note:
        assert live, (
            "the note sends readers to corpus/runs/*.json for the prefix "
            "annotation and no report there has one any more. A run has "
            "overwritten them; repoint the note at git history."
        )
        return

    assert "git log -S sampling_note" in note, (
        "no live report carries the annotation, so the note must name where "
        "it went. It names neither the files nor git history."
    )
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True
        )

    # A shallow clone has no history to search, and `git log -S` says so by
    # exiting 0 with no output - indistinguishable from "the annotation was
    # never there". CI checks out with fetch-depth: 0 so this really runs;
    # anywhere else, say why it did not rather than passing quietly.
    if git("rev-parse", "--git-dir").returncode != 0:
        pytest.skip("not a git checkout, e.g. an unpacked tarball")
    if git("rev-parse", "--is-shallow-repository").stdout.strip() == "true":
        pytest.skip(
            "shallow clone: no history for `git log -S` to search, so the "
            "note's pointer cannot be verified here. CI uses fetch-depth: 0."
        )

    found = git("log", "-S", "sampling_note", "--oneline", "--", "corpus/runs/")
    assert found.returncode == 0, found.stderr
    assert found.stdout.strip(), (
        "the note tells the reader to run `git log -S sampling_note -- "
        "corpus/runs/` and that search finds nothing."
    )


def test_the_fetch_route_is_shown(runs):
    """
    Which of the two routes answered. They are tested to agree; showing it
    means a reader does not have to rely on that test having run.
    """
    _report(runs / "a.json", "heuristic-reference", TODAY, prompts_source="datasets")

    assert "via datasets" in run_freshness.table(run_freshness.collect(runs, TODAY))
