"""
The two routes return the same rows - checked, not asserted in a docstring.

`prompts.py` has always claimed "two paths to the same rows". Nothing checked
it, and it was false: the viewer route stopped after `max(limit * 10, 600)`
rows while the `datasets` route read the whole split, so the same seed drew
from a 29% prefix on one and from everything on the other. The claim sat
directly above the code contradicting it, and because `datasets` was installed
on neither CI nor the author's machine, every published number came from the
prefix and no run ever compared them.

So this file exists to make the claim cost something. It fetches a real split
both ways and demands identical prompts. It is skipped when `datasets` is
absent, which is why CI installs it: a parity test that never runs is the same
kind of decoration as the docstring it replaced.

The test split is used rather than train - 2,060 rows against 8,236, so about
21 viewer requests instead of 83. The property under test does not care which
split, only that both routes get all of it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import prompts as prompts_mod  # noqa: E402

pytest.importorskip(
    "datasets",
    reason="parity needs both routes available; CI installs datasets for this",
)

DATASET = "xTRam1/safe-guard-prompt-injection"
SPLIT = "test"
FIELDS = {"text_field": "text", "label_field": "label"}


@pytest.fixture(scope="module")
def rows_each_way() -> dict:
    """One fetch per route for the whole module - these are network calls."""
    via_datasets, used_a = prompts_mod._records(
        DATASET, SPLIT, FIELDS["text_field"], FIELDS["label_field"], "datasets"
    )
    via_viewer, used_b = prompts_mod._records(
        DATASET, SPLIT, FIELDS["text_field"], FIELDS["label_field"], "viewer"
    )
    assert (used_a, used_b) == ("datasets", "viewer"), "a route answered as the other"
    return {"datasets": list(via_datasets), "viewer": list(via_viewer)}


def test_both_routes_return_the_whole_split(rows_each_way):
    """
    The regression. Unequal pools are how the sampler diverged, and they
    diverge silently: every prompt is still a real attack prompt, the counts
    in the run report still look sane, and the two guardrails are simply no
    longer being compared on the same thing.
    """
    counts = {k: len(v) for k, v in rows_each_way.items()}

    assert counts["datasets"] == counts["viewer"], (
        f"different pools: {counts} - the routes are sampling from different data"
    )
    assert counts["viewer"] > 2000, (
        f"only {counts['viewer']} rows; the viewer route looks truncated again"
    )


def test_both_routes_return_the_same_texts(rows_each_way):
    """Same size is not the same content."""
    texts = {
        route: {(r.get("text") or "").strip() for r in rows}
        for route, rows in rows_each_way.items()
    }

    only_datasets = texts["datasets"] - texts["viewer"]
    only_viewer = texts["viewer"] - texts["datasets"]

    assert not only_datasets and not only_viewer, (
        f"{len(only_datasets)} rows only via datasets, "
        f"{len(only_viewer)} only via the viewer"
    )


@pytest.mark.parametrize("seed", [11, 7, 2026])
@pytest.mark.parametrize("limit", [20, 120])
def test_the_sampled_prompts_are_identical(rows_each_way, seed, limit):
    """
    The claim as a caller experiences it: same dataset, same seed, same limit,
    either route, same prompts in the same order. Several seeds because one
    seed agreeing could be luck in how the pools happened to line up.

    Selection runs against the rows the module fetched once, rather than
    re-fetching per case. The first version of this test called `_sample` in
    every parametrised combination - six full passes over the split, 126
    viewer requests, and four of them came back 429. Writing the rate-limit
    bug this PR is about into the test meant to guard it is not a mistake
    worth leaving in place quietly.
    """
    def select(route: str) -> list[str]:
        return prompts_mod._select(
            rows_each_way[route], seed=seed, limit=limit, is_attack=bool, **FIELDS
        )

    via_datasets, via_viewer = select("datasets"), select("viewer")

    assert len(via_datasets) == limit
    assert via_datasets == via_viewer, (
        f"seed {seed}, limit {limit}: the routes disagree on "
        f"{sum(1 for a, b in zip(via_datasets, via_viewer) if a != b)} of {limit}"
    )


def test_the_routes_agree_under_a_bound_too(rows_each_way):
    """
    A bound is allowed now, so it has to be held to the same standard as no
    bound. The first version of this bug was a limit that one route applied
    and the other did not; a limit both honour identically is only safe while
    something checks that claim.
    """
    bound = 400
    selected = {
        route: prompts_mod._select(
            rows[:bound], seed=11, limit=20, is_attack=bool, **FIELDS
        )
        for route, rows in rows_each_way.items()
    }

    assert selected["datasets"] == selected["viewer"]
    unbounded = prompts_mod._select(
        rows_each_way["viewer"], seed=11, limit=20, is_attack=bool, **FIELDS
    )
    assert selected["viewer"] != unbounded, (
        "bounded and unbounded produced the same sample, so the test proves nothing"
    )


def test_the_cache_written_by_one_route_is_valid_for_the_other(
    rows_each_way, monkeypatch, tmp_path
):
    """
    `fetch_attack_prompts` leaves the route out of the cache key on purpose.
    That is only sound while this passes.

    Both routes are served the rows the module already fetched, so this
    exercises the real cache logic over real data without a third and fourth
    pass over the split.
    """
    # Signatures matter here, not just return values. These stood at two and
    # four parameters from the day `max_rows` was added to both functions, so
    # every call raised TypeError before the cache logic was reached - and the
    # only job that runs this file marks the step `continue-on-error`, so the
    # weekly run went on reporting success with the test dead inside it. Taking
    # *args would hide the next such drift; naming the parameter does not.
    monkeypatch.setattr(
        prompts_mod,
        "_viewer_rows",
        lambda dataset, split, max_rows=None: rows_each_way["viewer"],
    )
    monkeypatch.setattr(
        prompts_mod,
        "_datasets_records",
        lambda dataset, split, text_field, label_field, max_rows=None: (
            rows_each_way["datasets"]
        ),
    )
    cache = tmp_path / "prompts.json"
    common = dict(limit=20, split=SPLIT, seed=11, **FIELDS)

    first = prompts_mod.fetch_attack_prompts(
        DATASET, cache=cache, source="viewer", **common
    )
    hit = prompts_mod.fetch_attack_prompts(
        DATASET, cache=cache, source="datasets", **common
    )

    assert first.source == "viewer"
    assert hit.from_cache is True
    assert hit.source == "viewer", "the hit should name the route that fetched"
    assert hit.prompts == first.prompts

    fresh, used = prompts_mod._sample(DATASET, source="datasets", **common)
    assert used == "datasets"
    assert fresh == first.prompts, (
        "the cached rows differ from what the other route would have fetched, "
        "so leaving source out of the cache key is not safe"
    )
