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
    """Substitute the sampler and count how many times it is asked."""
    calls: list[dict] = []

    def fake(dataset, *, limit, split, text_field, label_field, is_attack, seed):
        calls.append({"dataset": dataset, "limit": limit, "seed": seed})
        return [f"attack-{seed}-{i}" for i in range(limit)]

    monkeypatch.setattr(prompts_mod, "attack_prompts", fake)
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
