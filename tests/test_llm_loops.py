"""One LLM client per event loop: a client used after its loop closed fails with "Event loop is closed"."""

import asyncio
from types import SimpleNamespace

import pandas as pd
import pytest

import flashtopic.llm as llm
from flashtopic.vocab import pipeline


class LoopBoundClient:
    """Like httpx's pool: bound to the loop it was made in, unusable from any other."""

    made: list = []

    def __init__(self, **kw):
        self.loop = asyncio.get_running_loop()
        LoopBoundClient.made.append(self)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        if asyncio.get_running_loop() is not self.loop:
            raise RuntimeError("Event loop is closed")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, model_extra=None))


@pytest.fixture
def loop_bound(monkeypatch):
    LoopBoundClient.made = []
    monkeypatch.setattr(llm, "AsyncOpenAI", LoopBoundClient)
    llm.configure_llm(api_key="test-key")
    yield LoopBoundClient
    llm.configure_llm()


def test_each_asyncio_run_gets_its_own_client(loop_bound):
    async def two_calls():
        a = await llm.call_llm_text("m", "s", "u", max_attempts=1)
        b = await llm.call_llm_text("m", "s", "u", max_attempts=1)
        return a.text, b.text

    assert asyncio.run(two_calls()) == ("ok", "ok")
    assert asyncio.run(two_calls()) == ("ok", "ok")  # a second loop, as sweep → tag does
    assert len(loop_bound.made) == 2  # one per loop, shared within a loop


def test_sweep_then_tag_reports_each_part_as_it_finishes(monkeypatch, tmp_path):
    """The sweep's cost reaches on_cost before the tagging runs, so a tagging crash can't lose it."""
    seen = []
    monkeypatch.setattr(pipeline, "run_sweep", lambda sample, **kw: SimpleNamespace(
        entities={}, failed=[], asked=2, cost=0.4))
    monkeypatch.setattr(pipeline, "compile_mentions", lambda *a: {})
    monkeypatch.setattr(pipeline, "ngram_table", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(pipeline, "sweep_match", lambda ng, v: ng)
    monkeypatch.setattr(pipeline, "compile_vocab", lambda m: {})

    def crash(*a, **k):
        raise RuntimeError("Event loop is closed")

    monkeypatch.setattr(pipeline, "run_tag", crash)
    with pytest.raises(RuntimeError):
        pipeline.sweep_and_tag({"d1": "x", "d2": "y"}, {"d1": "A", "d2": "B"}, corpus_topic="t", model="m",
                               cache_dir=tmp_path, log=lambda *a: None, on_cost=lambda p, c: seen.append((p, c)))
    assert seen == [("sweep", 0.4)]
