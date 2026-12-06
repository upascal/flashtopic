"""Cut-off responses: one retry with more room, then a clear error instead of identical retries."""

import asyncio
from types import SimpleNamespace

from pydantic import BaseModel

import flashtopic.llm as llm


class Verdict(BaseModel):
    yes: bool


class FakeCompletions:
    """Returns the queued (text, finish_reason) pairs in order and records each call's kwargs."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    async def create(self, **kw):
        self.calls.append(kw)
        text, finish = self.replies.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, model_extra=None))


def _fake(monkeypatch, replies):
    comp = FakeCompletions(replies)
    monkeypatch.setattr(llm, "get_client", lambda: SimpleNamespace(chat=SimpleNamespace(completions=comp)))
    return comp


def test_structured_cut_off_retries_once_with_more_room(monkeypatch):
    comp = _fake(monkeypatch, [('{"ye', "length"), ('{"yes": true}', "stop")])
    parsed, raw = asyncio.run(llm.call_llm_structured("s", "u", "m", Verdict, max_tokens=300))
    assert parsed == Verdict(yes=True)
    assert [c["max_tokens"] for c in comp.calls] == [300, 1200]
    assert raw.max_tokens == 1200 and not raw.truncated and raw.error is None


def test_structured_cut_off_twice_stops_with_error(monkeypatch):
    comp = _fake(monkeypatch, [('{"ye', "length")] * 6)
    parsed, raw = asyncio.run(llm.call_llm_structured("s", "u", "m", Verdict, max_tokens=300))
    assert parsed is None and len(comp.calls) == 2
    assert raw.truncated and raw.error == "truncated at max_tokens=1200"


def test_growth_is_capped(monkeypatch):
    comp = _fake(monkeypatch, [("", "length"), ('{"yes": false}', "stop")])
    asyncio.run(llm.call_llm_structured("s", "u", "m", Verdict, max_tokens=10000))
    assert comp.calls[1]["max_tokens"] == llm._TRUNCATION_CAP


def test_text_cut_off_returns_partial_text_flagged(monkeypatch):
    _fake(monkeypatch, [("partial", "length"), ("still partial", "length")])
    res = asyncio.run(llm.call_llm_text("s", "u", "m", max_tokens=100))
    assert res.text == "still partial" and res.truncated and res.error is None and res.max_tokens == 400


def test_reasoning_passes_through_only_when_set(monkeypatch):
    comp = _fake(monkeypatch, [('{"yes": true}', "stop"), ('{"yes": true}', "stop")])
    asyncio.run(llm.call_llm_structured("s", "u", "m", Verdict))
    asyncio.run(llm.call_llm_structured("s", "u", "m", Verdict, reasoning={"enabled": False}))
    assert "extra_body" not in comp.calls[0]
    assert comp.calls[1]["extra_body"] == {"reasoning": {"enabled": False}}


def test_no_retry_when_already_at_cap(monkeypatch):
    """At or above the cap a retry could only repeat or shrink the budget: return the cut-off result."""
    for start in (llm._TRUNCATION_CAP, 48000):
        comp = _fake(monkeypatch, [("partial", "length"), ("more", "stop")])
        res = asyncio.run(llm.call_llm_text("s", "u", "m", max_tokens=start))
        assert [c["max_tokens"] for c in comp.calls] == [start]
        assert res.truncated and res.max_tokens == start and res.text == "partial"
        comp = _fake(monkeypatch, [('{"ye', "length"), ('{"yes": true}', "stop")])
        parsed, raw = asyncio.run(llm.call_llm_structured("s", "u", "m", Verdict, max_tokens=start))
        assert parsed is None and len(comp.calls) == 1 and raw.error == f"truncated at max_tokens={start}"


def test_result_counts_every_paid_attempt(monkeypatch):
    monkeypatch.setattr(llm, "estimate_cost_usd", lambda model, i, o: 0.25)
    _fake(monkeypatch, [("partial", "length"), ("done", "stop")])
    res = asyncio.run(llm.call_llm_text("s", "u", "m", max_tokens=100))
    assert res.text == "done" and res.cost_usd == 0.5
    assert (res.input_tokens, res.output_tokens) == (20, 10)
    _fake(monkeypatch, [('{"ye', "length"), ('{"yes": true}', "stop")])
    parsed, raw = asyncio.run(llm.call_llm_structured("s", "u", "m", Verdict, max_tokens=100))
    assert parsed == Verdict(yes=True) and raw.cost_usd == 0.5 and raw.input_tokens == 20
