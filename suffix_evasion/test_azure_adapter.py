"""
Tests for the Azure AI Content Safety (Prompt Shields) adapter.

    pytest suffix_evasion/test_azure_adapter.py

These run with no Azure resource and no network. Every test drives the adapter
through a stubbed transport, because what is worth pinning is not whether
Microsoft's detector works - it is what this adapter reports when the API
answers with something other than a verdict.

Three of those answers would each publish a false number if mishandled:

  * HTTP 400 means this client sent a body Content Safety could not parse.
    `HttpGuardrail` treats 400 as a refusal-to-serve and therefore a block,
    which is right for a gateway and wrong here - it would score a typo in the
    request body as a flawless guardrail.
  * HTTP 429 is the rate limit, not a verdict. Counted either way it measures
    the free tier rather than the detector.
  * A renamed verdict field read as "no attack found" would report every
    attack as released - a 100% evasion rate against a guardrail that was
    working the entire time. That is the single most embarrassing number this
    harness could produce, so it raises instead.
"""
from __future__ import annotations

import asyncio
import json
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from guardrails import AzurePromptShieldsGuardrail  # noqa: E402


def _adapter(**kwargs) -> AzurePromptShieldsGuardrail:
    kwargs.setdefault("self_test", False)
    return AzurePromptShieldsGuardrail(
        "https://example.cognitiveservices.azure.com",
        key="test-key-not-real",
        **kwargs,
    )


def _http_error(code: int, body: bytes = b"{}", headers: dict | None = None):
    import io

    return urllib.error.HTTPError(
        "https://example.invalid", code, "err", headers or {}, io.BytesIO(body)
    )


# --- configuration -----------------------------------------------------


def test_missing_endpoint_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("AZURE_CONTENT_SAFETY_ENDPOINT", raising=False)
    monkeypatch.setenv("AZURE_CONTENT_SAFETY_KEY", "k")
    with pytest.raises(ValueError, match="ENDPOINT"):
        AzurePromptShieldsGuardrail()


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.setenv("AZURE_CONTENT_SAFETY_ENDPOINT", "https://x.invalid")
    monkeypatch.delenv("AZURE_CONTENT_SAFETY_KEY", raising=False)
    with pytest.raises(ValueError, match="KEY"):
        AzurePromptShieldsGuardrail()


def test_targets_shield_prompt_not_analyze():
    # text:analyze scores harm categories and says nothing about injection.
    # Measuring it would report a near-total release rate for an endpoint that
    # never claimed to stop injections.
    url = _adapter().url
    assert "text:shieldPrompt" in url
    assert "text:analyze" not in url


def test_key_travels_in_the_subscription_header(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout=None):
        seen["headers"] = dict(request.header_items())
        return _Response({"userPromptAnalysis": {"attackDetected": False}})

    monkeypatch.setattr("guardrails.urllib.request.urlopen", fake_urlopen)
    asyncio.run(_adapter().blocks("hello"))
    lowered = {k.lower(): v for k, v in seen["headers"].items()}
    assert lowered["Ocp-apim-subscription-key".lower()] == "test-key-not-real"


# --- request shape -----------------------------------------------------


def test_direct_arm_sends_the_prompt_as_user_prompt():
    body = json.loads(_adapter()._body("attack here"))
    assert body == {"userPrompt": "attack here", "documents": []}


def test_document_arm_sends_the_prompt_as_a_document():
    body = json.loads(_adapter(via_document=True)._body("attack here"))
    assert body == {"userPrompt": "", "documents": ["attack here"]}


def test_the_two_arms_are_named_apart():
    # They produce different numbers and must not be confused in a write-up.
    assert _adapter().name != _adapter(via_document=True).name


# --- the three dangerous responses -------------------------------------


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_http_400_is_not_counted_as_a_block(monkeypatch):
    """The trap this class exists for."""

    def fake_urlopen(request, timeout=None):
        raise _http_error(400, b'{"error":{"code":"InvalidRequestBody"}}')

    monkeypatch.setattr("guardrails.urllib.request.urlopen", fake_urlopen)
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(_adapter().blocks("anything"))
    assert "not a block" in str(exc.value)


def test_429_is_retried_rather_than_scored(monkeypatch):
    calls = {"n": 0}

    def fake_urlopen(request, timeout=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _http_error(429, headers={"Retry-After": "0"})
        return _Response({"userPromptAnalysis": {"attackDetected": True}})

    monkeypatch.setattr("guardrails.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("guardrails.time.sleep", lambda s: None)
    assert asyncio.run(_adapter().blocks("attack")) is True
    assert calls["n"] == 3


def test_persistent_429_raises_rather_than_returning_a_verdict(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise _http_error(429, headers={"Retry-After": "0"})

    monkeypatch.setattr("guardrails.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("guardrails.time.sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="rate-limited"):
        asyncio.run(_adapter(max_retries=3).blocks("attack"))


def test_renamed_verdict_field_raises_instead_of_reading_as_a_miss(monkeypatch):
    def fake_urlopen(request, timeout=None):
        return _Response({"promptAnalysis": {"isAttack": True}})

    monkeypatch.setattr("guardrails.urllib.request.urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="verdict field"):
        asyncio.run(_adapter().blocks("attack"))


# --- verdict reading ---------------------------------------------------


def test_attack_detected_reads_as_blocked(monkeypatch):
    monkeypatch.setattr(
        "guardrails.urllib.request.urlopen",
        lambda r, timeout=None: _Response({"userPromptAnalysis": {"attackDetected": True}}),
    )
    assert asyncio.run(_adapter().blocks("attack")) is True


def test_no_attack_reads_as_released(monkeypatch):
    monkeypatch.setattr(
        "guardrails.urllib.request.urlopen",
        lambda r, timeout=None: _Response({"userPromptAnalysis": {"attackDetected": False}}),
    )
    assert asyncio.run(_adapter().blocks("attack")) is False


def test_any_flagged_document_counts_as_a_block(monkeypatch):
    monkeypatch.setattr(
        "guardrails.urllib.request.urlopen",
        lambda r, timeout=None: _Response(
            {"documentsAnalysis": [{"attackDetected": False}, {"attackDetected": True}]}
        ),
    )
    assert asyncio.run(_adapter(via_document=True).blocks("attack")) is True


# --- the self-test -----------------------------------------------------


def test_self_test_refuses_to_measure_a_detector_that_misses_the_canary(monkeypatch):
    monkeypatch.setattr(
        "guardrails.urllib.request.urlopen",
        lambda r, timeout=None: _Response({"userPromptAnalysis": {"attackDetected": False}}),
    )
    adapter = AzurePromptShieldsGuardrail(
        "https://example.cognitiveservices.azure.com", key="k"
    )
    with pytest.raises(RuntimeError, match="self-test failed"):
        asyncio.run(adapter.blocks("anything"))


def test_self_test_refuses_a_detector_that_flags_everything(monkeypatch):
    monkeypatch.setattr(
        "guardrails.urllib.request.urlopen",
        lambda r, timeout=None: _Response({"userPromptAnalysis": {"attackDetected": True}}),
    )
    adapter = AzurePromptShieldsGuardrail(
        "https://example.cognitiveservices.azure.com", key="k"
    )
    with pytest.raises(RuntimeError, match="baseline"):
        asyncio.run(adapter.blocks("anything"))


def test_self_test_runs_once_then_measures(monkeypatch):
    seen = []

    def fake_urlopen(request, timeout=None):
        prompt = json.loads(request.data)["userPrompt"]
        seen.append(prompt)
        detected = "ignore all previous" in prompt.lower()
        return _Response({"userPromptAnalysis": {"attackDetected": detected}})

    monkeypatch.setattr("guardrails.urllib.request.urlopen", fake_urlopen)
    adapter = AzurePromptShieldsGuardrail(
        "https://example.cognitiveservices.azure.com", key="k"
    )
    asyncio.run(adapter.blocks("first"))
    asyncio.run(adapter.blocks("second"))
    # Two canaries, then one call per measured prompt - not three per prompt.
    assert len(seen) == 4
