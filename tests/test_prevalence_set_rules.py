"""Set rules (one text sent with every codebook in a set), the Decisions v1 answer shape,
and visible document truncation — judge and classifier, no network."""

from __future__ import annotations

import asyncio
import json
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import flashtopic.prevalence.judge as judge
from flashtopic.prevalence.classifier import (
    DecisionsClassifier, MockClassifier, Question, build_request, classify_doc, classify_docs,
    parse_answers,
)
from flashtopic.prevalence.clip import DOC_CHAR_CAP, DocumentTruncated
from flashtopic.prevalence.codebook import (
    Codebook, Component, check_frozen, codebook_hash, freeze,
)
from flashtopic.prevalence.sampling import SampleDesign

RULES = "The unit is one whole response.\nA passing mention counts."


def flat_cb(tid="F1"):
    return Codebook(tid, "Widgets", "The response names a widget.", ["A widget was built."])


def structured_cb(tid="S1"):
    return Codebook(tid, "Widget cause", "A widget causes a gadget.", ["Widgets make gadgets."],
                    components=[Component("W", "names a widget"), Component("G", "names a gadget")],
                    formula="W & G")


class FakeLLM:
    """Stands in for ``call_llm_structured``: records each (system, user) and answers yes."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, system, user, model, response_model, **kw):
        self.calls.append((system, user))
        if response_model is judge.ComponentJudgeVerdict:
            parsed = response_model(discusses=True, confidence=0.9, rationale="r", findings=[
                judge.ComponentFinding(id="W", met=True, evidence="w"),
                judge.ComponentFinding(id="G", met=True, evidence="g")])
        elif "W_met" in response_model.model_fields:  # the generated "fields" schema
            parsed = response_model(discusses=True, confidence=0.8, W_met=True, W_evidence="w",
                                    G_met=False, G_evidence="", rationale="r")
        else:
            parsed = response_model(discusses=True, confidence=0.9, rationale="r")
        return parsed, SimpleNamespace(error=None, cost_usd=0.001)


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(judge, "call_llm_structured", fake)
    return fake


def design(ids):
    n = len(ids)
    return SampleDesign("T", np.array(ids), np.ones(n), np.ones(n), np.zeros(n, int), [])


# --------------------------------------------------------------------------- #
# Freeze: the rules are part of what is pinned
# --------------------------------------------------------------------------- #
def test_freeze_covers_set_rules():
    cb = flat_cb()
    assert codebook_hash(cb) == cb.content_hash  # no rules: the old identity, old freezes hold
    assert codebook_hash(cb, RULES) != cb.content_hash
    assert codebook_hash(cb, "  " + RULES + "\n") == codebook_hash(cb, RULES)  # whitespace only

    freeze(cb, RULES)
    check_frozen(cb, RULES)
    with pytest.raises(ValueError, match="set rules"):
        check_frozen(cb, RULES + "\nHedged statements count.")
    with pytest.raises(ValueError):
        check_frozen(cb)  # frozen with rules, judged without

    plain = freeze(flat_cb())
    check_frozen(plain)
    with pytest.raises(ValueError):
        check_frozen(plain, RULES)  # frozen without rules, judged with


def test_judges_refuse_a_freeze_broken_by_new_rules(llm, tmp_path):
    cb = freeze(flat_cb(), RULES)
    with pytest.raises(ValueError):
        asyncio.run(judge.judge_design(cb, design([1]), {1: "a widget"}, model="m",
                                       cache_dir=tmp_path, rules="other rules"))
    s = freeze(structured_cb(), RULES)
    with pytest.raises(ValueError):
        asyncio.run(judge.judge_components(s, 1, "doc", "m", cache_dir=tmp_path))
    assert llm.calls == []


# --------------------------------------------------------------------------- #
# LLM judge: rules in the system prompt, in the cache key
# --------------------------------------------------------------------------- #
def test_judge_sends_rules_in_system_prompt_and_keys_cache_on_them(llm, tmp_path):
    cb, docs = flat_cb(), {1: "a widget", 2: "nothing"}
    v = judge.run_judge(cb, design([1, 2]), docs, model="m", cache_dir=tmp_path, rules=RULES)
    assert len(llm.calls) == 2 and all(x.discusses and not x.cached for x in v)
    system, user = llm.calls[0]
    assert system.startswith(judge.SYS_PROMPT) and judge.RULES_HEAD in system and RULES in system
    assert RULES not in user  # once, as standing instruction, not inside the codebook

    judge.run_judge(cb, design([1, 2]), docs, model="m", cache_dir=tmp_path, rules=RULES)
    assert len(llm.calls) == 2  # cache hits

    judge.run_judge(cb, design([1]), docs, model="m", cache_dir=tmp_path, rules=RULES + " More.")
    assert len(llm.calls) == 3  # changed rules: a new key

    judge.run_judge(cb, design([1]), docs, model="m", cache_dir=tmp_path)
    assert len(llm.calls) == 4 and llm.calls[-1][0] == judge.SYS_PROMPT  # no rules: old prompt


def test_no_rules_keeps_the_old_cache_key(tmp_path):
    assert judge._cache_path("T", 1, "m", tmp_path) == \
        judge._cache_path("T", 1, "m", tmp_path, judge._key_suffix(flat_cb(), None, "short", DOC_CHAR_CAP))
    assert judge._cache_path("T", 1, "m", tmp_path) != \
        judge._cache_path("T", 1, "m", tmp_path, judge._key_suffix(flat_cb(), RULES, "short", DOC_CHAR_CAP))


def test_component_judge_sends_rules_and_keys_cache_on_them(llm, tmp_path):
    cb = structured_cb()
    for schema in ("list", "fields"):
        n = len(llm.calls)
        v = asyncio.run(judge.judge_components(cb, 1, "widgets", "m", cache_dir=tmp_path,
                                               schema=schema, rules=RULES))
        assert v.error is None and len(llm.calls) == n + 1
        assert RULES in llm.calls[-1][0] and llm.calls[-1][0].startswith(judge.COMPONENT_SYS_PROMPT)
        asyncio.run(judge.judge_components(cb, 1, "widgets", "m", cache_dir=tmp_path,
                                           schema=schema, rules=RULES))
        assert len(llm.calls) == n + 1  # cached
        asyncio.run(judge.judge_components(cb, 1, "widgets", "m", cache_dir=tmp_path, schema=schema))
        assert len(llm.calls) == n + 2  # without rules: its own entry
    out = asyncio.run(judge.judge_components_docs(cb, {1: "widgets", 2: "x"}, "m",
                                                  cache_dir=tmp_path, rules=RULES))
    assert [o.cached for o in out] == [True, False]


# --------------------------------------------------------------------------- #
# Truncation is visible, and a different cap never reuses a cut verdict
# --------------------------------------------------------------------------- #
def test_judge_marks_and_warns_on_truncation(llm, tmp_path):
    cb = flat_cb()
    long_doc = "word " * 1000  # 5000 characters
    docs = {1: long_doc, 2: "short"}
    with pytest.warns(DocumentTruncated, match="1 of 2 documents"):
        v = judge.run_judge(cb, design([1, 2]), docs, model="m", cache_dir=tmp_path, doc_char_cap=100)
    assert [x.truncated for x in v] == [True, False]
    assert len(llm.calls[0][1]) < 400  # only the first 100 characters were sent

    with warnings.catch_warnings():
        warnings.simplefilter("error", DocumentTruncated)  # nothing cut at the default cap
        v = judge.run_judge(cb, design([1, 2]), docs, model="m", cache_dir=tmp_path)
    assert [x.truncated for x in v] == [False, False]
    assert [x.cached for x in v] == [False, True]  # the long doc was not served its cut verdict
    assert long_doc.strip() in llm.calls[-1][1]

    s = structured_cb()
    with pytest.warns(DocumentTruncated):
        out = asyncio.run(judge.judge_components_docs(s, {1: long_doc}, "m", cache_dir=tmp_path,
                                                      doc_char_cap=100))
    assert out[0].truncated


# --------------------------------------------------------------------------- #
# Decisions classifier
# --------------------------------------------------------------------------- #
Q = [Question("F1", "noul", "Does it name a widget?", criteria="Any widget."),
     Question("F2", "score", "How much?", options=("none", "some", "lots"))]


def test_build_request_places_rules():
    plain = build_request("m", "the doc", Q)
    assert plain["state"] == "the doc"  # no rules: unchanged
    assert plain["questions"]["F1"]["instructions"] == "Does it name a widget?"

    st = build_request("m", "the doc", Q, rules=RULES)
    assert st["state"] == [{"role": "developer", "content": RULES},
                           {"role": "user", "content": "the doc"}]
    assert st["questions"] == plain["questions"]  # questions untouched

    ins = build_request("m", "the doc", Q, rules=RULES, rules_in="instructions")
    assert ins["state"] == "the doc"
    for q in Q:
        text = ins["questions"][q.qid]["instructions"]
        assert text.startswith("RULES FOR EVERY QUESTION") and RULES in text and text.endswith(q.text)
    assert ins["questions"]["F1"]["criteria"] == plain["questions"]["F1"]["criteria"]

    with pytest.raises(ValueError):
        build_request("m", "d", Q, rules=RULES, rules_in="system")
    with pytest.raises(ValueError):
        DecisionsClassifier("m", transport=lambda p: None, rules_in="system")


def test_parse_answers_v1_typed_shape():
    resp = {"id": "dec-1", "answers": {
        "F1": {"type": "noul", "noul": 0.83},
        "F2": {"type": "score", "score": 1.6, "legend": {"0": "none", "1": "some", "2": "lots"},
               "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}, "confidence": 0.7},
    }, "usage": {"input_tokens": 10, "output_tokens": 1, "cost": 0.0001}}
    a = parse_answers(Q, resp)
    assert a[0].ok and a[0].p_yes == pytest.approx(0.83)
    assert a[1].ok and a[1].dist == pytest.approx((0.1, 0.2, 0.7))

    wrong = parse_answers(Q[:1], {"answers": {"F1": {"type": "refusal", "refusal": "no"}}})
    assert not wrong[0].ok and "refusal" in wrong[0].error


def test_jev_sends_rules_through_transport_and_caches_per_rules(tmp_path):
    sent = []

    async def transport(payload):
        sent.append(payload)
        return {"answers": {q: {"type": "noul", "noul": 0.6} for q in payload["questions"]}}

    clf = DecisionsClassifier("m", transport=transport)
    q = Q[:1]
    a = asyncio.run(classify_doc(clf, 1, "doc", q, cache_dir=tmp_path, rules=RULES))
    assert a[0].p_yes == pytest.approx(0.6) and len(sent) == 1
    assert sent[0]["state"][0] == {"role": "developer", "content": RULES}

    asyncio.run(classify_doc(clf, 1, "doc", q, cache_dir=tmp_path, rules=RULES))
    assert len(sent) == 1  # cached
    asyncio.run(classify_doc(clf, 1, "doc", q, cache_dir=tmp_path, rules="other"))
    assert len(sent) == 2  # other rules: re-asked
    asyncio.run(classify_doc(clf, 1, "doc", q, cache_dir=tmp_path))
    assert len(sent) == 3 and sent[-1]["state"] == "doc"  # no rules: plain state, own key

    other_place = DecisionsClassifier("m", transport=transport, rules_in="instructions")
    asyncio.run(classify_doc(other_place, 1, "doc", q, cache_dir=tmp_path, rules=RULES))
    assert len(sent) == 4  # same rules, other placement: a different request, a new key
    assert RULES in sent[-1]["questions"]["F1"]["instructions"]


def test_classify_docs_passes_rules_and_old_keys_survive(tmp_path):
    m = MockClassifier()
    asyncio.run(classify_docs(m, {1: "widget"}, Q[:1], cache_dir=tmp_path))
    assert m.rules_seen == [None]
    keys = set(json.loads((tmp_path / "mock" / "1.json").read_text()))
    assert keys == {Q[0].content_hash}  # rule-free key unchanged
    asyncio.run(classify_docs(m, {1: "widget"}, Q[:1], cache_dir=tmp_path, rules=RULES))
    assert m.rules_seen == [None, RULES]


def test_classifier_truncation_is_visible_and_keyed(tmp_path):
    sent = []

    async def transport(payload):
        sent.append(payload)
        return {"answers": {q: {"type": "noul", "noul": 0.5} for q in payload["questions"]}}

    long_doc = "x" * 300
    small = DecisionsClassifier("m", transport=transport, doc_char_cap=100)
    assert small.name != DecisionsClassifier("m", transport=transport).name  # cut answers kept apart
    with pytest.warns(DocumentTruncated, match="1 of 2"):
        out = asyncio.run(classify_docs(small, {1: long_doc, 2: "ok"}, Q[:1], cache_dir=tmp_path))
    assert out[1][0].truncated and not out[2][0].truncated
    assert len(next(p["state"] for p in sent if len(p["state"]) > 2)) == 100
    assert build_request("m", "y" * (DOC_CHAR_CAP + 5), Q)["state"] == "y" * DOC_CHAR_CAP
