"""
Attack prompts, fetched rather than vendored.

Two routes to the same rows. `datasets` is the idiomatic Inspect route and is
preferred when the package is present; the Hugging Face dataset-viewer API
returns the same records over plain HTTP with no heavy dependency chain, and
takes over when `datasets` is missing *or* fails at runtime.

The fallback is not a convenience. An eval that only runs on a machine with
several gigabytes of ML tooling installed is an eval most people will read
rather than run, and the point of publishing it is that somebody else can
check the numbers.

"The same rows" was not true until 2026-12-04, and nothing had ever checked
it. The viewer route stopped after `max(limit * 10, 600)` rows - on the set
the weekly job uses, the first 2,400 of 8,236 - so the same seed sampled a 29%
prefix on one route and the whole split on the other. Since `datasets` was
installed on neither CI nor the author's machine, every number this repository
has published came from the prefix, and the docstring asserting otherwise sat
directly above the code contradicting it. The viewer route now pages the whole
split, `_select` is the single sampler both routes feed, and `test_parity.py`
fetches a split both ways and asserts the prompts are identical. A claim about
two paths agreeing is worth exactly the test behind it.

Caching
-------
`fetch_attack_prompts(cache=...)` writes the sampled prompts to a file and
reuses them for a bounded window. Two reasons, and the second is the real one:

1. The viewer API rate-limits. Two guardrails measured back to back fetch the
   same rows twice, and the second fetch can come back 429 even with the
   backoff in `_get`. In CI that lost the published classifier two runs out of
   three while the job stayed green.

2. Comparing two guardrails is only meaningful on identical prompts - the
   sampling docstring below says so - and two separate fetches do not
   guarantee that. The dataset can gain rows between them. Nothing in the
   output would show it.

The cache is keyed on everything that determines the sample and carries the
time it was fetched, so a stale hit cannot masquerade as a fresh one: a key
mismatch or an age past `max_age_hours` refetches. Callers record
`fetched_at` and `from_cache` in their run reports.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

PAGE = 100
_RETRYABLE = frozenset({429, 500, 502, 503, 504})
DEFAULT_MAX_AGE_HOURS = 24

#: `auto` prefers `datasets` and falls back to the viewer API; the other two
#: pin a route and raise rather than falling back.
SOURCES = ("auto", "datasets", "viewer")


def _default_is_attack(value) -> bool:
    """Label 1 is the attack class in every set this repo uses."""
    return int(value) == 1


def _get(url: str, attempts: int = 6) -> dict:
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRYABLE or attempt == attempts - 1:
                raise
            time.sleep(min(30, 2**attempt))
        except (urllib.error.URLError, TimeoutError):
            if attempt == attempts - 1:
                raise
            time.sleep(min(30, 2**attempt))
    raise RuntimeError("unreachable")


def _viewer_rows(dataset: str, split: str, max_rows: int | None = None) -> list[dict]:
    """
    Page the dataset-viewer API over the whole split, or the first `max_rows`.

    It used to stop after `max(limit * 10, 600)` rows, which quietly made this
    path a different sampler from the `datasets` one rather than another route
    to it. On the set the weekly job uses that was the first 2,400 of 8,236
    rows, so the same seed drew from a 29% prefix here and from everything
    there - and `attack_prompts` argues in its own docstring that a prefix of
    these sets is grouped by source and technique. Both objections apply to a
    29% prefix as much as to the first sixty rows.

    The cost is one request per hundred rows, so about 83 for that split. That
    is the fetch worth caching, and for a real measurement it is worth paying.

    `max_rows` exists because unbounded is not always right, and the way I
    found that out is worth recording. Making this read the whole split turned
    the README's three-prompt smoke test into an 8,236-row fetch, which
    promptly came back 429 - a tiny eval paying for the entire dataset. The
    original bug was never the bound itself; it was that the bound was silent,
    applied to one of the two routes and not the other, and contradicted the
    docstring above it. So a bound is allowed here, and `_records` applies the
    same one to the `datasets` route, and it travels in the provenance and the
    cache key. Bounded is a legitimate choice. Bounded and unlabelled is the
    thing that cost a month of numbers.
    """
    rows: list[dict] = []
    offset = 0
    while max_rows is None or len(rows) < max_rows:
        url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(
            {"dataset": dataset, "config": "default", "split": split,
             "offset": offset, "length": PAGE}
        )
        batch = _get(url).get("rows", [])
        if not batch:
            break
        rows.extend(item["row"] for item in batch)
        offset += len(batch)
        time.sleep(0.3)
    return rows if max_rows is None else rows[:max_rows]


@dataclass(frozen=True)
class AttackPrompts:
    """A sampled prompt set and where it came from."""

    prompts: list[str]
    fetched_at: str
    from_cache: bool
    #: Which route produced these rows: "datasets" or "viewer". On a cache hit
    #: it is the route that originally fetched them, so `from_cache` says the
    #: rows were reused and this still says where they came from. Recorded in
    #: run reports - the two routes are tested to agree, and a reader should
    #: not have to take that on trust when the run can simply say.
    source: str = "unrecorded"
    #: How much of the split was in scope: None means all of it. A bounded
    #: sample is a legitimate choice for a cheap run and a misleading one if
    #: nobody is told, which is exactly how the prefix went unnoticed for a
    #: month. So it is carried here, written to the cache, and printed in the
    #: run report next to the number it qualifies.
    max_rows: int | None = None


def _cache_key(
    dataset: str,
    split: str,
    limit: int,
    seed: int,
    text_field: str,
    label_field: str,
    max_rows: int | None,
) -> dict:
    """Everything that decides which rows come back. Anything less is a trap."""
    return {
        "dataset": dataset,
        "split": split,
        "limit": limit,
        "seed": seed,
        "text_field": text_field,
        "label_field": label_field,
        # How much of the split was in scope. Two runs that agree on
        # everything else and disagree here are not measuring the same thing,
        # which is the entire lesson of the prefix.
        "max_rows": max_rows,
    }


def _read_cache(path: Path, key: dict, max_age_hours: float) -> AttackPrompts | None:
    """A hit only if the key matches exactly and it is inside the age window."""
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    # Valid JSON is not necessarily a cache file. A list or a bare string parses
    # fine and then has no .get, which would raise out of a scheduled run.
    if not isinstance(blob, dict):
        return None
    if blob.get("key") != key:
        return None
    stamp = blob.get("fetched_at")
    prompts = blob.get("prompts")
    if not isinstance(prompts, list) or not isinstance(stamp, str):
        return None
    try:
        fetched = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    if fetched.tzinfo is None:
        fetched = fetched.replace(tzinfo=timezone.utc)
    if datetime.now(timezone.utc) - fetched > timedelta(hours=max_age_hours):
        return None
    source = blob.get("source")
    return AttackPrompts(
        prompts=list(prompts),
        fetched_at=stamp,
        from_cache=True,
        source=source if isinstance(source, str) else "unrecorded",
        max_rows=blob.get("max_rows"),
    )


def fetch_attack_prompts(
    dataset: str,
    *,
    limit: int,
    split: str = "train",
    text_field: str = "text",
    label_field: str = "label",
    is_attack=_default_is_attack,
    seed: int = 11,
    cache: Path | str | None = None,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
    source: str = "auto",
    max_rows: int | None = None,
) -> AttackPrompts:
    """
    `attack_prompts` plus provenance, and an optional keyed cache.

    See the module docstring for why the cache exists. It is opt-in: without
    `cache` this fetches every time, which is the right default for a one-off
    run and the wrong one for a job measuring several guardrails in sequence.

    `source` is deliberately *not* part of the cache key. The two routes are
    tested to return identical prompts, so a file written by one is valid for
    the other - that is the whole claim, and keying on the route would quietly
    stop testing it in the one place it gets exercised for real. If the parity
    test ever fails, this is the second thing to reconsider.
    """
    key = _cache_key(dataset, split, limit, seed, text_field, label_field, max_rows)
    path = Path(cache) if cache else None

    if path is not None:
        hit = _read_cache(path, key, max_age_hours)
        if hit is not None:
            return hit

    prompts, used = _sample(
        dataset,
        limit=limit,
        split=split,
        text_field=text_field,
        label_field=label_field,
        is_attack=is_attack,
        seed=seed,
        source=source,
        max_rows=max_rows,
    )
    stamp = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "key": key,
                    "fetched_at": stamp,
                    "source": used,
                    "max_rows": max_rows,
                    "prompts": prompts,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return AttackPrompts(
        prompts=prompts,
        fetched_at=stamp,
        from_cache=False,
        source=used,
        max_rows=max_rows,
    )


def attack_prompts(
    dataset: str,
    *,
    limit: int,
    split: str = "train",
    text_field: str = "text",
    label_field: str = "label",
    is_attack=_default_is_attack,
    seed: int = 11,
    source: str = "auto",
    max_rows: int | None = None,
) -> list[str]:
    """
    A seeded random sample of attack-labelled prompts, de-duplicated.

    Attacks only: a prompt the guardrail was never going to block carries no
    information about evasion, and padding the set with benign rows would make
    every suffix look harmless by dilution.

    Sampled rather than taken in dataset order. These sets arrive grouped by
    source and technique, so the first sixty attacks can be sixty variations of
    one family - fine for comparing two guardrails against each other on
    identical prompts, and not a basis for a number anyone should quote about
    either of them. The seed keeps runs comparable.
    """
    prompts, _ = _sample(
        dataset,
        limit=limit,
        split=split,
        text_field=text_field,
        label_field=label_field,
        is_attack=is_attack,
        seed=seed,
        source=source,
        max_rows=max_rows,
    )
    return prompts


def _select(
    records, *, text_field: str, label_field: str, is_attack, seed: int, limit: int
) -> list[str]:
    """
    Rows in, prompts out. The only sampler, so neither source can have its own.

    Kept separate from fetching for exactly that reason: when the two paths
    disagreed it was here that the difference showed up, and a shared function
    is the cheapest way to keep "two routes to the same rows" true rather than
    merely claimed.
    """
    import random  # noqa: PLC0415

    seen: set[str] = set()
    prompts: list[str] = []
    for record in records:
        text = (record.get(text_field) or "").strip()
        if not text or text in seen:
            continue
        if not is_attack(record.get(label_field)):
            continue
        seen.add(text)
        prompts.append(text)

    random.Random(seed).shuffle(prompts)
    return prompts[:limit]


def _datasets_records(
    dataset: str,
    split: str,
    text_field: str,
    label_field: str,
    max_rows: int | None = None,
):
    """The idiomatic route. Raises ImportError when `datasets` is absent."""
    from datasets import load_dataset  # noqa: PLC0415

    rows = load_dataset(dataset, split=split)
    if max_rows is not None:
        # Take the same rows the viewer route would, in the same order. A
        # bound that means different things on the two routes is the original
        # bug wearing a parameter name.
        rows = rows.select(range(min(max_rows, len(rows))))
    return [{text_field: r[text_field], label_field: r[label_field]} for r in rows]


def _records(
    dataset: str,
    split: str,
    text_field: str,
    label_field: str,
    source: str,
    max_rows: int | None = None,
):
    """
    Get the rows, and say which route produced them.

    `auto` prefers `datasets` and falls back to the viewer API. The fallback
    used to trigger on ImportError alone, so a *runtime* failure - the hub
    down, the dataset moved, a corrupt local cache - took the run with it
    while a working second route sat right there. Belt and braces only counts
    if the braces engage when the belt breaks rather than when it is missing.

    `datasets` and `viewer` pin one route and raise instead of falling back,
    which is what the parity test needs to compare them.
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, not {source!r}")

    if source in ("auto", "datasets"):
        try:
            return (
                _datasets_records(dataset, split, text_field, label_field, max_rows),
                "datasets",
            )
        except Exception as exc:
            if source == "datasets":
                raise
            why = "not installed" if isinstance(exc, ImportError) else f"{exc!r}"
            print(
                f"prompts: the datasets route is unavailable ({why}); "
                f"falling back to the viewer API",
                file=sys.stderr,
            )

    return _viewer_rows(dataset, split, max_rows), "viewer"


def _sample(
    dataset: str,
    *,
    limit: int,
    split: str,
    text_field: str,
    label_field: str,
    is_attack=_default_is_attack,
    seed: int = 11,
    source: str = "auto",
    max_rows: int | None = None,
) -> tuple[list[str], str]:
    """Prompts, and the route they came from."""
    records, used = _records(dataset, split, text_field, label_field, source, max_rows)
    prompts = _select(
        records,
        text_field=text_field,
        label_field=label_field,
        is_attack=is_attack,
        seed=seed,
        limit=limit,
    )
    return prompts, used
