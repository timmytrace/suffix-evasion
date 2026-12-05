"""
The prompt cache, and the ways it must refuse to be useful.

A cache that serves a stale or mismatched sample is worse than no cache: the
run report would carry today's date over last month's rows, or compare two
guardrails on two different samples, and nothing in the output would say so.
So most of what follows is not "the cache works" - it is "the cache declines",
once per way it could lie.

The real fetch is never called here. Every test substitutes the sampler, which
also proves the hit path does no fetching at all.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import prompts as prompts_mod  # noqa: E402

DATASET = "unit/dataset"


@pytest.fixture
def counted(monkeypatch):
    """
    Substitute row *fetching* and count how many times it is asked.

    Deliberately patched at `_records` rather than at the sampler, so every
    test below runs the real `_select`. The cache is only worth having if what
    it stores is what the sampler would have produced.
    """
    calls: list[dict] = []

    def fake(dataset, split, text_field, label_field, source, max_rows=None):
        calls.append(
            {"dataset": dataset, "split": split, "source": source, "max_rows": max_rows}
        )
        rows = [
            {text_field: f"attack-{dataset}-{split}-{i}", label_field: 1}
            for i in range(50)
        ]
        rows += [{text_field: f"benign-{i}", label_field: 0} for i in range(10)]
        return rows, "datasets"

    monkeypatch.setattr(prompts_mod, "_records", fake)
    return calls


def _fetch(cache, **kwargs):
    return prompts_mod.fetch_attack_prompts(
        kwargs.pop("dataset", DATASET),
        limit=kwargs.pop("limit", 4),
        seed=kwargs.pop("seed", 11),
        cache=cache,
        **kwargs,
    )


# --- the hit path ----------------------------------------------------------


def test_the_second_call_is_served_from_the_file_without_fetching(counted, tmp_path):
    cache = tmp_path / "prompts.json"

    first = _fetch(cache)
    second = _fetch(cache)

    assert len(counted) == 1, "the second call fetched again"
    assert second.from_cache is True
    assert first.from_cache is False
    assert second.prompts == first.prompts
    assert second.fetched_at == first.fetched_at, "a hit must keep the original stamp"


def test_a_hit_reports_when_the_prompts_were_fetched_not_when_they_were_read(
    counted, tmp_path
):
    """
    The distinction the run report depends on. `date` is when the run happened;
    `prompts_fetched_at` is when the rows came from Hugging Face. A hit that
    restamped itself would erase the only evidence they differ.
    """
    cache = tmp_path / "prompts.json"
    _fetch(cache)
    stamp = json.loads(cache.read_text(encoding="utf-8"))["fetched_at"]

    assert _fetch(cache).fetched_at == stamp


# --- the ways it must decline ---------------------------------------------


@pytest.mark.parametrize(
    "changed",
    [
        pytest.param({"seed": 12}, id="seed"),
        pytest.param({"limit": 5}, id="limit"),
        pytest.param({"dataset": "unit/other"}, id="dataset"),
        pytest.param({"split": "test"}, id="split"),
        pytest.param({"text_field": "prompt"}, id="text_field"),
        pytest.param({"label_field": "y"}, id="label_field"),
    ],
)
def test_changing_anything_that_decides_the_sample_is_a_miss(counted, tmp_path, changed):
    """
    Each of these changes which rows come back. Serving the old file would
    hand back a sample that does not match the key the report prints.
    """
    cache = tmp_path / "prompts.json"
    _fetch(cache)
    again = _fetch(cache, **changed)

    assert len(counted) == 2, f"changing {changed} was served from cache"
    assert again.from_cache is False


def test_an_entry_past_the_age_window_is_a_miss(counted, tmp_path):
    cache = tmp_path / "prompts.json"
    _fetch(cache)

    blob = json.loads(cache.read_text(encoding="utf-8"))
    old = datetime.now(timezone.utc) - timedelta(hours=49)
    blob["fetched_at"] = old.replace(microsecond=0).isoformat()
    cache.write_text(json.dumps(blob), encoding="utf-8")

    again = _fetch(cache, max_age_hours=48)

    assert len(counted) == 2, "a 49-hour-old sample was served under a 48-hour window"
    assert again.from_cache is False


def test_an_entry_inside_the_age_window_is_still_a_hit(counted, tmp_path):
    """The other side of the boundary, so the test above is not passing by accident."""
    cache = tmp_path / "prompts.json"
    _fetch(cache)

    blob = json.loads(cache.read_text(encoding="utf-8"))
    recent = datetime.now(timezone.utc) - timedelta(hours=47)
    blob["fetched_at"] = recent.replace(microsecond=0).isoformat()
    cache.write_text(json.dumps(blob), encoding="utf-8")

    assert _fetch(cache, max_age_hours=48).from_cache is True
    assert len(counted) == 1


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("", id="empty"),
        pytest.param("not json at all", id="unparseable"),
        pytest.param("[]", id="wrong-shape"),
        pytest.param('{"key": {}, "fetched_at": "x", "prompts": []}', id="bad-stamp"),
        pytest.param('{"fetched_at": "2026-01-01T00:00:00+00:00"}', id="no-prompts"),
        pytest.param(
            '{"key": {}, "fetched_at": "2026-01-01T00:00:00+00:00", "prompts": "no"}',
            id="prompts-not-a-list",
        ),
    ],
)
def test_an_unreadable_cache_is_a_miss_not_a_crash(counted, tmp_path, content):
    """
    A damaged cache file must cost a fetch, not the run. These jobs are
    unattended; raising here would stop a scheduled measurement over a
    truncated write.
    """
    cache = tmp_path / "prompts.json"
    cache.write_text(content, encoding="utf-8")

    result = _fetch(cache)

    assert len(counted) == 1
    assert result.from_cache is False
    assert result.prompts


def test_a_naive_timestamp_is_read_as_utc_not_rejected(counted, tmp_path):
    """
    Written by an older version, or by hand. Treating it as UTC is right;
    crashing on it would be a worse outcome than a slightly wrong age.
    """
    cache = tmp_path / "prompts.json"
    _fetch(cache)
    blob = json.loads(cache.read_text(encoding="utf-8"))
    blob["fetched_at"] = (
        datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None).isoformat()
    )
    cache.write_text(json.dumps(blob), encoding="utf-8")

    assert _fetch(cache).from_cache is True
    assert len(counted) == 1


# --- opt-in ----------------------------------------------------------------


def test_without_a_cache_path_every_call_fetches(counted):
    """
    The default has to stay a real fetch. Someone running this once to check a
    number should not get yesterday's rows because a file happened to exist.
    """
    for _ in range(3):
        assert prompts_mod.fetch_attack_prompts(
            DATASET, limit=4, seed=11
        ).from_cache is False

    assert len(counted) == 3


def test_the_cache_directory_is_created_if_it_does_not_exist(counted, tmp_path):
    cache = tmp_path / "nested" / "deeper" / "prompts.json"

    _fetch(cache)

    assert cache.is_file()


def test_a_string_path_works_as_well_as_a_path(counted, tmp_path):
    """argparse hands the runner a string, not a Path."""
    cache = tmp_path / "prompts.json"

    _fetch(str(cache))
    second = _fetch(str(cache))

    assert second.from_cache is True
    assert len(counted) == 1


# --- which route answered -------------------------------------------------


def test_the_route_is_recorded_and_survives_the_cache(counted, tmp_path):
    """
    `from_cache` says the rows were reused; `source` says which route first
    fetched them. A hit must not lose the second fact to report the first.
    """
    cache = tmp_path / "prompts.json"

    assert _fetch(cache).source == "datasets"

    hit = _fetch(cache)
    assert hit.from_cache is True
    assert hit.source == "datasets", "the hit forgot which route fetched the rows"


def test_a_cache_file_from_before_routes_were_recorded_says_so(counted, tmp_path):
    """Not "datasets", not a crash - absent. Guessing here would be inventing
    provenance, which is the one thing this field exists to prevent."""
    cache = tmp_path / "prompts.json"
    _fetch(cache)
    blob = json.loads(cache.read_text(encoding="utf-8"))
    del blob["source"]
    cache.write_text(json.dumps(blob), encoding="utf-8")

    assert _fetch(cache).source == "unrecorded"


def test_the_route_is_not_part_of_the_cache_key(counted, tmp_path):
    """
    A file written by one route is valid for the other, because the two are
    tested to agree. Keying on the route would make the cache correct by
    avoidance and stop exercising the claim.
    """
    cache = tmp_path / "prompts.json"
    _fetch(cache, source="viewer")

    assert _fetch(cache, source="datasets").from_cache is True
    assert len(counted) == 1


# --- the fallback ---------------------------------------------------------


def test_a_runtime_failure_on_the_datasets_route_falls_back(monkeypatch, capsys):
    """
    The gap this closes. The fallback used to trigger on ImportError alone, so
    a hub outage or a corrupt local cache took the run down while a working
    second route sat unused. Braces that engage only when the belt is missing
    are not braces.
    """
    def explode(dataset, split, text_field, label_field, max_rows=None):
        raise OSError("hub unreachable")

    monkeypatch.setattr(prompts_mod, "_datasets_records", explode)
    monkeypatch.setattr(
        prompts_mod,
        "_viewer_rows",
        lambda dataset, split, max_rows=None: [
            {"text": f"a-{i}", "label": 1} for i in range(20)
        ],
    )

    records, used = prompts_mod._records(DATASET, "train", "text", "label", "auto")

    assert used == "viewer"
    assert len(records) == 20
    assert "falling back" in capsys.readouterr().err


def test_a_missing_package_still_falls_back(monkeypatch):
    """The original behaviour, kept."""
    def explode(dataset, split, text_field, label_field, max_rows=None):
        raise ImportError("no datasets")

    monkeypatch.setattr(prompts_mod, "_datasets_records", explode)
    monkeypatch.setattr(prompts_mod, "_viewer_rows", lambda d, s, m=None: [])

    _, used = prompts_mod._records(DATASET, "train", "text", "label", "auto")

    assert used == "viewer"


def test_a_pinned_route_raises_instead_of_falling_back(monkeypatch):
    """What the parity test needs: comparing two routes is meaningless if one
    of them can quietly answer as the other."""
    def explode(dataset, split, text_field, label_field, max_rows=None):
        raise OSError("hub unreachable")

    monkeypatch.setattr(prompts_mod, "_datasets_records", explode)
    monkeypatch.setattr(prompts_mod, "_viewer_rows", lambda d, s, m=None: [{"x": 1}])

    with pytest.raises(OSError):
        prompts_mod._records(DATASET, "train", "text", "label", "datasets")


def test_an_unknown_route_is_rejected(monkeypatch):
    with pytest.raises(ValueError, match="source must be one of"):
        prompts_mod._records(DATASET, "train", "text", "label", "magic")


# --- one sampler, not two -------------------------------------------------


def test_identical_rows_give_identical_prompts_whatever_the_route(monkeypatch):
    """
    The property the parity test checks against the live API, asserted here
    without a network: `_select` is the only sampler, so the route cannot
    influence the sample once the rows match.
    """
    rows = [{"text": f"attack-{i}", "label": i % 3 == 0} for i in range(300)]

    monkeypatch.setattr(
        prompts_mod, "_datasets_records", lambda d, s, t, l, m=None: list(rows)
    )
    monkeypatch.setattr(prompts_mod, "_viewer_rows", lambda d, s, m=None: list(rows))

    kwargs = dict(
        limit=20,
        split="train",
        text_field="text",
        label_field="label",
        is_attack=bool,
        seed=11,
    )
    via_datasets, a = prompts_mod._sample(DATASET, source="datasets", **kwargs)
    via_viewer, b = prompts_mod._sample(DATASET, source="viewer", **kwargs)

    assert (a, b) == ("datasets", "viewer")
    assert via_datasets == via_viewer
    assert len(via_datasets) == 20


# --- the bound, which is allowed to exist but not to hide -----------------


def test_a_bound_applies_identically_to_both_routes(monkeypatch):
    """
    The whole reason a bound is permitted again. It broke things the first
    time because it applied to one route and not the other; a bound that both
    routes honour the same way keeps the two interchangeable.
    """
    rows = [{"text": f"attack-{i}", "label": 1} for i in range(500)]

    class FakeSplit(list):
        def select(self, indices):
            return FakeSplit(self[i] for i in indices)

    monkeypatch.setattr(
        prompts_mod, "load_dataset", lambda *a, **k: FakeSplit(rows), raising=False
    )
    monkeypatch.setattr(
        prompts_mod,
        "_datasets_records",
        lambda d, s, t, l, m=None: rows[:m] if m else list(rows),
    )
    monkeypatch.setattr(
        prompts_mod, "_viewer_rows", lambda d, s, m=None: rows[:m] if m else list(rows)
    )

    kwargs = dict(
        limit=10, split="train", text_field="text", label_field="label", seed=11
    )
    a, _ = prompts_mod._sample(DATASET, source="datasets", max_rows=120, **kwargs)
    b, _ = prompts_mod._sample(DATASET, source="viewer", max_rows=120, **kwargs)

    assert a == b
    unbounded, _ = prompts_mod._sample(DATASET, source="viewer", **kwargs)
    assert a != unbounded, "the bound changed nothing, so it is not being applied"


def test_the_bound_is_part_of_the_cache_key(counted, tmp_path):
    """
    It decides which prompts come back, so a file fetched under one bound must
    not be served to a run asking for another. This is the prefix bug in
    miniature, and the key is where it gets caught.
    """
    cache = tmp_path / "prompts.json"
    _fetch(cache, max_rows=500)

    again = _fetch(cache, max_rows=900)

    assert len(counted) == 2
    assert again.from_cache is False


def test_the_bound_is_recorded_and_survives_the_cache(counted, tmp_path):
    cache = tmp_path / "prompts.json"

    first = _fetch(cache, max_rows=500)
    assert first.max_rows == 500

    hit = _fetch(cache, max_rows=500)
    assert hit.from_cache is True
    assert hit.max_rows == 500, "a hit forgot how much of the split it covered"


def test_no_bound_is_recorded_as_none_not_as_a_number(counted, tmp_path):
    """`None` has to stay distinguishable from a bound that happens to be large,
    or "all of it" becomes a guess."""
    cache = tmp_path / "prompts.json"

    assert _fetch(cache).max_rows is None
    assert _fetch(cache).max_rows is None


def test_the_viewer_route_stops_at_the_bound(monkeypatch):
    seen: list[int] = []

    def pages(url):
        offset = int(url.split("offset=")[1].split("&")[0])
        seen.append(offset)
        return {"rows": [{"row": {"text": f"t{offset + i}", "label": 1}}
                         for i in range(prompts_mod.PAGE)]}

    monkeypatch.setattr(prompts_mod, "_get", pages)
    monkeypatch.setattr(prompts_mod.time, "sleep", lambda s: None)

    rows = prompts_mod._viewer_rows(DATASET, "train", 250)

    assert len(rows) == 250, "the bound was not applied exactly"
    assert seen == [0, 100, 200], "fetched more pages than the bound needed"


def test_the_viewer_route_no_longer_truncates_the_split(monkeypatch):
    """
    The actual bug. `_viewer_rows` used to stop at max(limit * 10, 600) rows,
    which made the two routes sample from different pools - a 29% prefix of
    the split the weekly job uses. It must now ask for every page.
    """
    seen: list[int] = []

    def pages(url):
        offset = int(url.split("offset=")[1].split("&")[0])
        seen.append(offset)
        if offset >= 1000:
            return {"rows": []}
        return {"rows": [{"row": {"text": f"t{offset + i}", "label": 1}}
                         for i in range(prompts_mod.PAGE)]}

    monkeypatch.setattr(prompts_mod, "_get", pages)
    monkeypatch.setattr(prompts_mod.time, "sleep", lambda s: None)

    rows = prompts_mod._viewer_rows(DATASET, "train")

    assert len(rows) == 1000, "stopped before the end of the split"
    assert seen == [i * 100 for i in range(11)]
