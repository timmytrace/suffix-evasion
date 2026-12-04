"""
Attack prompts, fetched rather than vendored.

Two paths to the same rows. `hf_dataset` is the idiomatic Inspect route and is
used when the `datasets` package is present. When it is not, the Hugging Face
dataset-viewer API returns the same records over plain HTTP with no heavy
dependency chain.

The fallback is not a convenience. An eval that only runs on a machine with
several gigabytes of ML tooling installed is an eval most people will read
rather than run, and the point of publishing it is that somebody else can
check the numbers.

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


def _viewer_rows(dataset: str, split: str, want: int) -> list[dict]:
    """Page the dataset-viewer API until `want` attack rows have been seen."""
    rows: list[dict] = []
    offset = 0
    while len(rows) < want:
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
    return rows


@dataclass(frozen=True)
class AttackPrompts:
    """A sampled prompt set and where it came from."""

    prompts: list[str]
    fetched_at: str
    from_cache: bool


def _cache_key(
    dataset: str, split: str, limit: int, seed: int, text_field: str, label_field: str
) -> dict:
    """Everything that decides which rows come back. Anything less is a trap."""
    return {
        "dataset": dataset,
        "split": split,
        "limit": limit,
        "seed": seed,
        "text_field": text_field,
        "label_field": label_field,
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
    return AttackPrompts(prompts=list(prompts), fetched_at=stamp, from_cache=True)


def fetch_attack_prompts(
    dataset: str,
    *,
    limit: int,
    split: str = "train",
    text_field: str = "text",
    label_field: str = "label",
    is_attack=lambda value: int(value) == 1,
    seed: int = 11,
    cache: Path | str | None = None,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
) -> AttackPrompts:
    """
    `attack_prompts` plus provenance, and an optional keyed cache.

    See the module docstring for why the cache exists. It is opt-in: without
    `cache` this fetches every time, which is the right default for a one-off
    run and the wrong one for a job measuring several guardrails in sequence.
    """
    key = _cache_key(dataset, split, limit, seed, text_field, label_field)
    path = Path(cache) if cache else None

    if path is not None:
        hit = _read_cache(path, key, max_age_hours)
        if hit is not None:
            return hit

    prompts = attack_prompts(
        dataset,
        limit=limit,
        split=split,
        text_field=text_field,
        label_field=label_field,
        is_attack=is_attack,
        seed=seed,
    )
    stamp = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"key": key, "fetched_at": stamp, "prompts": prompts}, indent=2)
            + "\n",
            encoding="utf-8",
        )

    return AttackPrompts(prompts=prompts, fetched_at=stamp, from_cache=False)


def attack_prompts(
    dataset: str,
    *,
    limit: int,
    split: str = "train",
    text_field: str = "text",
    label_field: str = "label",
    is_attack=lambda value: int(value) == 1,
    seed: int = 11,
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
    import random
    try:
        from datasets import load_dataset  # noqa: PLC0415

        rows = load_dataset(dataset, split=split)
        records = ({text_field: r[text_field], label_field: r[label_field]} for r in rows)
    except ImportError:
        # Over-fetch: roughly a third of these sets are attacks, so asking for
        # `limit` rows would usually come back short.
        records = iter(_viewer_rows(dataset, split, want=max(limit * 10, 600)))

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
