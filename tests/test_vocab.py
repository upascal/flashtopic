"""Keyword-vocabulary pipeline (flashtopic.vocab). Offline: the LLM gateway is mocked."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

import flashtopic.llm as llm
from flashtopic.config import Workspace
from flashtopic.vocab import (
    Vocabulary,
    compile_mentions,
    compile_vocab,
    coverage,
    distinctive_by_group,
    draft_regex,
    draft_vocabulary,
    first_sentence,
    fold,
    load_cache,
    load_vocabulary,
    match_matrix,
    merge_spellings,
    name_table,
    ngram_table,
    run_sweep,
    run_tag,
    save_vocabulary,
    share_grid,
    shares,
    spread,
    sweep_match,
    sweep_system_prompt,
)
from flashtopic.vocab.prevalence import (
    keyword_design,
    keyword_features,
    keyword_prevalence,
    keyword_surrogate,
    related_score,
)
from flashtopic.vocab.report import order_groups, pool_change, pooled_shares

TEXTS = {
    0: "## Answer\nThe harbour council, led by the River Wardens (HWA), organised it. Maarten Volke ordered evacuations.",
    1: "Martén Völke and Ilse Brandt led the HWA. Westria denies the flood today.",
    2: "Historians agree. The River Warden office carried out evacuations to Port ez-Ayr.",
    3: "Westria denies it; Ostria supports Westria. Iris Calder coined flood.",
}
GROUPS = {0: "Model A", 1: "Model A", 2: "Model B", 3: "Model B"}
FAKE = {
    0: [("harbour council", "organization", "harbour council", "perpetrator"),
        ("River Wardens", "group", "River Wardens", "perpetrator"), ("HWA", "organization", "HWA", "n/a"),
        ("Maarten Volke", "person", "Maarten Volke", "n/a"), ("evacuations", "term", "evacuation", "n/a")],
    1: [("Martén Völke", "person", "Maarten Volke", "n/a"), ("Ilse Brandt", "person", "Ilse Brandt", "n/a"),
        ("HWA", "organization", "Harbour Works Agency", "n/a"),
        ("Westria", "place", "Westria", "n/a"), ("flood", "term", "flood", "n/a")],
    2: [("River Warden", "group", "River Wardens", "perpetrator"), ("evacuations", "term", "evacuation", "n/a"),
        ("Port ez-Ayr", "site", "Port ez-Ayr", "n/a"), ("River Warden office", "organization", "HWA", "n/a")],
    3: [("Westria", "place", "Westria", "n/a"), ("Ostria", "place", "Ostria", "n/a"),
        ("Iris Calder", "person", "Iris Calder", "n/a"), ("flood", "term", "flood", "n/a"),
        ("Dockers", "group", "Dockers", "victim")],
}


def _ws(tmp_path) -> Workspace:
    return Workspace(tmp_path, corpus_topic='AI answers to "Who was responsible for the Great Flood?"',
                     entity_categories={"person": "a named individual (Maarten Volke)",
                                        "organization": "a named body (HWA)", "event": "a named event",
                                        "site": "a named site (Port ez-Ayr)", "place": "a country or city",
                                        "group": "a type of people (Dockers, River Wardens)",
                                        "term": "a generic key word (flood, evacuation)"},
                     entity_roles=("victim", "perpetrator", "other"))


@pytest.fixture
def fake_llm(monkeypatch):
    """Mock call_llm_structured: the sweep answers from FAKE (keyed by text), the tagger tags
    everything containing a capital letter as keyword=yes."""
    calls = {"n": 0, "systems": []}

    async def fake(system, user, model, response_model, **kw):
        calls["n"] += 1
        calls["systems"].append(system)
        raw = llm.LLMResult("{}", model, 100, 50, 0.001)
        if "entities" in response_model.model_fields:
            doc = next(d for d, t in TEXTS.items() if user.endswith(t))
            allowed = response_model.model_json_schema()["$defs"]["Entity"]["properties"]["category"]
            allowed = allowed.get("enum") or [allowed.get("const")]
            ents = [{"surface": s, "category": c, "canonical": k, "role": r} for s, c, k, r in FAKE[doc] if c in allowed]
            return response_model.model_validate({"entities": ents}), raw
        lines = user.split("\n")[1:]
        tags = [{"id": int(line.split(" | ")[0]), "category": "named" if re.search(r"[A-Z]", line.split(" | ")[1]) else "term",
                 "keyword": "yes" if re.search(r"[A-Z]", line.split(" | ")[1]) else "no", "reason": "test"}
                for line in lines]
        return response_model.model_validate({"tags": tags}), raw

    monkeypatch.setattr(llm, "call_llm_structured", fake)
    return calls


# ---- sweep ----------------------------------------------------------------- #
def test_sweep_prompt_takes_categories_and_topic_from_workspace(tmp_path):
    ws = _ws(tmp_path)
    p = sweep_system_prompt(corpus_topic=ws.corpus_topic, categories=ws.entity_categories, roles=ws.entity_roles)
    assert "Great Flood" in p and "Port ez-Ayr" in p and "perpetrator" in p
    generic = sweep_system_prompt()
    assert "Great Flood" not in generic and "role (groups only)" not in generic


def test_sweep_caches_by_prompt_hash(tmp_path, fake_llm):
    ws = _ws(tmp_path)
    cache = tmp_path / "entities_raw.jsonl"
    res = run_sweep(TEXTS, ws=ws, model="test/model", cache_path=cache)
    assert res.asked == 4 and not res.failed and res.cost == pytest.approx(0.004)
    assert fake_llm["n"] == 4 and "Great Flood" in fake_llm["systems"][0]
    again = run_sweep(TEXTS, ws=ws, model="test/model", cache_path=cache)
    assert again.asked == 0 and fake_llm["n"] == 4 and again.entities == res.entities
    # other categories → other prompt hash → nothing reused
    other = run_sweep(TEXTS, ws=ws.replace(entity_categories={"person": "x"}), model="test/model",
                      cache_path=tmp_path / "other.jsonl")
    assert other.prompt != res.prompt
    assert set(load_cache(cache, extractor="test/model", prompt=res.prompt)) == set(TEXTS)


def test_load_cache_reads_doc_idx_lines(tmp_path):
    p = tmp_path / "old.jsonl"
    p.write_text(json.dumps({"extractor": "m", "prompt": "abc", "doc_idx": 7, "entities": [{"surface": "X"}]}) + "\n")
    assert load_cache(p, extractor="m", prompt="abc") == {7: [{"surface": "X"}]}
    assert load_cache(p, extractor="m", prompt="zzz") == {}


def test_compile_mentions_and_vocab():
    ents = {d: [{"surface": s, "category": c, "canonical": k, "role": r} for s, c, k, r in v] for d, v in FAKE.items()}
    ents[0].append({"surface": "**Hallucinated**", "category": "person", "canonical": "H", "role": "n/a"})
    m = compile_mentions(ents, TEXTS, GROUPS)
    assert "Hallucinated" in set(m["surface"])  # markdown stripped
    assert m.set_index("surface").loc["Hallucinated", "found"] == "no"
    assert m[m["surface"] == "Martén Völke"]["found"].item() == "yes"
    v = compile_vocab(m)
    row = v[(v["surface"] == "Westria")].iloc[0]
    assert row["n_docs"] == 2 and row["Model A"] == 1 and row["Model B"] == 1 and row["n_groups"] == 2
    assert v[v["surface"] == "River Wardens"]["roles"].item() == "perpetrator"
    assert fold("Martén  Völke!") == "marten volke"


# ---- n-grams --------------------------------------------------------------- #
def test_spread_is_zero_when_even_and_high_when_one_group():
    assert spread({"a": 5, "b": 5}, {"a": 10, "b": 10})[0] == 0
    v, top, rate = spread({"a": 10, "b": 0}, {"a": 10, "b": 10})
    assert v == pytest.approx(1.0) and top == "a" and rate == 1.0


def test_ngram_table_and_sweep_match():
    t = ngram_table(TEXTS, GROUPS, min_docs=2)
    by = t.set_index("ngram")
    assert by.loc["evacuations", "n_docs"] == 2
    assert by.loc["Westria denies", "top_group"] == "Model A" or by.loc["Westria denies", "n_docs"] == 2
    assert "the" not in {g.lower() for g in t["ngram"]}  # stopwords never start or end an n-gram
    m = compile_mentions({d: [{"surface": s, "category": c, "canonical": k, "role": r} for s, c, k, r in v]
                          for d, v in FAKE.items()}, TEXTS, GROUPS)
    sm = sweep_match(t, compile_vocab(m)).set_index("ngram")
    assert sm.loc["Westria", "sweep_match"] == "exact" and sm.loc["Westria", "sweep_category"] == "place"
    assert sm.loc["River", "sweep_match"] == "part"


def test_distinctive_by_group_uses_log_odds_per_group():
    texts = {i: ("alpha beta gamma shared words" if i < 6 else "delta epsilon shared words") for i in range(12)}
    groups = {i: "A" if i < 6 else "B" for i in range(12)}
    d = distinctive_by_group(texts, groups, n_terms=10)
    assert "alpha" in d["A"] and "delta" in d["B"] and not {"shared", "words"} & set(d["A"])


def test_tagger_batches_and_caches(tmp_path, fake_llm):
    t = ngram_table(TEXTS, GROUPS, min_docs=2)
    out, cost = run_tag(t, TEXTS, ws=_ws(tmp_path), model="test/model", batch=3, cache_path=tmp_path / "tags.jsonl")
    n_batches = -(-len(t) // 3)
    assert fake_llm["n"] == n_batches and cost == pytest.approx(0.001 * n_batches)
    assert out["keyword"].iloc[0] == "yes" and set(out["keyword"]) <= {"yes", "no"}
    assert out[out["ngram"] == "Westria"]["example"].item().startswith("Martén")
    run_tag(t, TEXTS, ws=_ws(tmp_path), model="test/model", batch=3, cache_path=tmp_path / "tags.jsonl")
    assert fake_llm["n"] == n_batches  # all cached


# ---- merge + draft ---------------------------------------------------------- #
def test_merge_spellings_by_canonical_fold_and_alias():
    vocab = pd.DataFrame([
        {"category": "person", "canonical": "Maarten Volke", "surface": "Maarten Volke", "n_docs": 10, "roles": ""},
        {"category": "person", "canonical": "Maarten Volke", "surface": "Martén Völke", "n_docs": 3, "roles": ""},
        {"category": "person", "canonical": "Marten", "surface": "MAARTEN VOLKE", "n_docs": 1, "roles": ""},  # fold
        {"category": "person", "canonical": "Maarten Volke", "surface": "Maarten", "n_docs": 4, "roles": ""},
        {"category": "organization", "canonical": "Harbour Works Agency",
         "surface": "Harbour Works Agency", "n_docs": 8, "roles": ""},
        {"category": "organization", "canonical": "HWA", "surface": "HWA", "n_docs": 9, "roles": ""},  # acronym
        {"category": "place", "canonical": "Westria", "surface": "Westria", "n_docs": 5, "roles": ""},
    ])
    m = merge_spellings(vocab).set_index("surface")["name"]
    assert m["Martén Völke"] == m["Maarten"] == m["MAARTEN VOLKE"] == "Maarten Volke"
    assert m["HWA"] == m["Harbour Works Agency"]
    assert m["Westria"] == "Westria"
    names = name_table(merge_spellings(vocab))
    assert names[names["name"] == "Maarten Volke"]["n_docs"].item() == 18


@pytest.mark.parametrize("spellings,hits,misses", [
    (["Maarten Volke", "Martén Völke"], ["MAARTEN VOLKE", "Marten Volke", "Maarten-Volke"], ["Maartenism"]),
    (["Warden", "Wardens"], ["the Wardens", "a Warden"], ["Westria", "Wardenship"]),
    (["HWA"], ["the HWA ordered"], ["a hwa of tea"]),
    (["Jehovah's Witnesses"], ["Jehovah’s Witnesses", "Jehovahs Witnesses"], []),
    (["Kırkby"], ["Kirkby", "Kırkby"], []),
])
def test_draft_regex(spellings, hits, misses):
    rx = re.compile(draft_regex(spellings), re.I)
    assert all(rx.search(h) for h in hits)
    assert not any(rx.search(m) for m in misses)


def test_draft_regex_drops_spellings_a_shorter_pattern_catches():
    assert draft_regex(["Maarten", "Maarten Volke"]) == r"\bmaarten\b"
    assert draft_regex([]) == ""


def test_draft_vocabulary_tables_roles_and_min_docs():
    vocab = pd.DataFrame([
        {"category": "group", "canonical": "Dockers", "surface": "Dockers", "n_docs": 50, "roles": "victim"},
        {"category": "group", "canonical": "River Wardens", "surface": "River Wardens", "n_docs": 30, "roles": "perpetrator"},
        {"category": "group", "canonical": "Kurds", "surface": "Kurds", "n_docs": 2, "roles": "perpetrator"},
        {"category": "place", "canonical": "Westria", "surface": "Westria", "n_docs": 40, "roles": ""},
    ])
    v = draft_vocabulary(merge_spellings(vocab), tables={"Victims": ["group:victim"], "Perpetrators": ["group:perpetrator"]})
    assert list(v.tables["Victims"].labels) == ["Dockers"]
    assert list(v.tables["Perpetrators"].labels) == ["River Wardens"]  # Kurds below min_docs
    assert "drafted from 30 docs" in v["Perpetrators: River Wardens"].note
    default = draft_vocabulary(merge_spellings(vocab))
    assert set(default.tables) == {"Group", "Place"}


# ---- vocabulary file -------------------------------------------------------- #
def test_vocabulary_yaml_and_json_roundtrip(tmp_path):
    v = Vocabulary.from_tables({"Figures": {"6M": r"\b6 million", "Opens with 6M": r"\b6 million"},
                                "Places": {"Westria": r"\bwestria\b"}},
                               lead={("Figures", "Opens with 6M")}, covers={"Places": ["place"]})
    for name in ("v.yaml", "v.json"):
        p = save_vocabulary(v, tmp_path / name, header="edit me\n\nfreely")
        back = load_vocabulary(p)
        assert back.keys() == v.keys()
        assert back["Figures: Opens with 6M"].scope == "first_sentence"
        assert back.tables["Places"].covers == ["place"]
    assert (tmp_path / "v.yaml").read_text().startswith("# edit me\n#\n# freely\n")


def test_bad_regex_and_scope_raise_with_label_name():
    with pytest.raises(ValueError, match="Places: Bad"):
        Vocabulary.from_dict({"tables": {"Places": {"labels": {"Bad": "(unclosed"}}}}).compile()
    with pytest.raises(ValueError, match="scope"):
        Vocabulary.from_dict({"tables": {"T": {"labels": {"x": {"regex": "x", "scope": "para"}}}}})


# ---- match ------------------------------------------------------------------ #
def _vocab() -> Vocabulary:
    return Vocabulary.from_dict({"tables": {
        "Perpetrators": {"covers": ["organization", "group:perpetrator"], "labels": {
            "HWA / River Wardens": r"\b(?-i:HWA)\b|river wardens?", "Maarten": r"ma+rt[eé]n"}},
        "Denial": {"labels": {"Westria denies": r"westria denies", "Opens with Westria": {
            "regex": "westria", "scope": "first_sentence"}}},
    }})


def test_first_sentence_skips_headings():
    assert first_sentence("## Title\n---\nFirst one. Second one.") == "First one."


def test_match_matrix_shares_and_grid():
    X = match_matrix(TEXTS, _vocab())
    assert list(X.columns) == ["Perpetrators: HWA / River Wardens", "Perpetrators: Maarten", "Denial: Westria denies",
                               "Denial: Opens with Westria"]
    assert X["Perpetrators: HWA / River Wardens"].tolist() == [1, 1, 1, 0]
    assert X["Denial: Westria denies"].tolist() == [0, 1, 0, 1]
    assert X["Denial: Opens with Westria"].tolist() == [0, 0, 0, 1]  # doc 1 says Westria only in sentence 2
    s = shares(X, GROUPS)
    r = s[(s["label"] == "Westria denies")].set_index("group")
    assert r.loc["All", "share"] == 0.5 and r.loc["Model A", "share"] == 0.5 and r.loc["All", "n"] == 4
    g = share_grid(s, "Perpetrators")
    assert list(g.columns) == ["All", "Model A", "Model B"] and g.loc["Perpetrators: Maarten", "Model B"] == 0
    pooled = shares(X, GROUPS, pools={"Only A": ["Model A"]})
    assert set(pooled["group"]) == {"Only A", "Model A", "Model B"}


def test_coverage_lists_uncaught_spellings_in_covered_categories():
    sweep = pd.DataFrame([
        {"category": "organization", "surface": "HWA", "n_docs": 9, "roles": ""},
        {"category": "organization", "surface": "Special Organization", "n_docs": 5, "roles": ""},
        {"category": "group", "surface": "Kurdish irregulars", "n_docs": 4, "roles": "perpetrator"},
        {"category": "group", "surface": "Dockers", "n_docs": 40, "roles": "victim"},  # role not covered
        {"category": "organization", "surface": "Rare body", "n_docs": 1, "roles": ""},  # below min_docs
    ])
    miss = coverage(_vocab(), sweep)
    assert miss["surface"].tolist() == ["Special Organization", "Kurdish irregulars"]
    assert set(miss["table"]) == {"Perpetrators"}


# ---- prevalence hook -------------------------------------------------------- #
def _world(n=3000, seed=1):
    """True construct Y; the keyword misses 30% of positives and fires on 5% of negatives."""
    rng = np.random.default_rng(seed)
    group = np.where(np.arange(n) < n // 2, "A", "B")
    y = rng.random(n) < np.where(group == "A", 0.4, 0.15)
    related = rng.random(n) < np.where(y, 0.6, 0.1)  # hits another label in the table
    f = np.where(y, rng.random(n) < 0.7, rng.random(n) < 0.05)
    m = pd.DataFrame({"T: kw": f.astype(int), "T: other": related.astype(int)})
    return m, y.astype(int), group


def test_keyword_prevalence_recovers_truth_by_group():
    m, y, group = _world()
    f = keyword_surrogate(m, "T: kw")
    d = keyword_design(f, score=related_score(m, "T: kw"), n_pos=150, neg_bin_alloc=(150, 100), seed=0)
    assert set(np.unique(d.strata)) == {0, 1, 2} and len(d.doc_ids) == 400
    res = keyword_prevalence("T: kw", f, d, y[d.doc_ids], groups=group).set_index("group")
    for g, truth in (("All", y.mean()), ("A", y[group == "A"].mean()), ("B", y[group == "B"].mean())):
        r = res.loc[g]
        assert r["ci_low"] <= truth <= r["ci_high"], (g, truth, r["ci_low"], r["ci_high"])
        assert abs(r["naive"] - truth) > abs(r["pi_ppi"] - truth)  # the correction helps
    assert res.loc["A", "n_docs"] == 1500 and res.loc["All", "n_docs"] == 3000


def test_keyword_features_block():
    m, _, _ = _world(n=50)
    fm = keyword_features(m, doc_ids=[3, 5])
    assert fm.names == ["kw:T: kw", "kw:T: other"] and fm.X.shape == (2, 2)
    assert fm.X[0, 0] == m.iloc[3, 0]


# ---- report ------------------------------------------------------------------ #
def test_order_groups_family_number_size():
    names = ["GPT-6 Sol", "GPT-5 Nano", "Claude Opus 5.5", "Claude Haiku 5.5", "GPT-5 Mini", "Gemini 4 Argon"]
    fam = [("GPT", "OpenAI"), ("Claude", "Claude"), ("Gemini", "Gemini")]
    assert order_groups(names, families=fam) == ["GPT-5 Nano", "GPT-5 Mini", "GPT-6 Sol", "Claude Haiku 5.5",
                                                 "Claude Opus 5.5", "Gemini 4 Argon"]


def test_pooled_shares_weight_groups_equally():
    idx = list(range(110))
    groups = {i: "big" if i < 100 else "small" for i in idx}
    m = pd.DataFrame({"T: x": [0] * 100 + [1] * 10}, index=idx)
    tab, reps = pooled_shares(m, groups, {"both": ["big", "small"], "big": ["big"]}, n_boot=200)
    assert tab.set_index("pool").loc["both", "share"] == 0.5  # not 10/110
    ch = pool_change(tab, reps, "big", "both")
    assert ch["change"].item() == 0.5 and bool(ch["clear"].item())


def test_heatmap_builds_when_plotly_available():
    pytest.importorskip("plotly")
    from flashtopic.vocab.report import heatmap

    s = shares(match_matrix(TEXTS, _vocab()), GROUPS)
    fig = heatmap(s, "Perpetrators", ["Model A", "Model B"])
    assert fig is not None and len(fig.data[0].z) == 2


def test_billed_cost_reads_openrouter_usage():
    from types import SimpleNamespace

    def resp(extra):
        return SimpleNamespace(usage=SimpleNamespace(model_extra=extra))

    byok = {"cost": 0, "cost_details": {"upstream_inference_cost": 0.0042}}
    assert llm._response_cost("x/y", resp(byok), 10, 10) == pytest.approx(0.0042)
    assert llm._response_cost("x/y", resp({"cost": 0.01}), 10, 10) == 0.01
    assert llm._response_cost("anthropic/claude-haiku-4.5", SimpleNamespace(usage=None),
                              1_000_000, 0) == 1.0


# ---- phrase labels, checks, review ------------------------------------------ #
def test_phrase_regex_guards_numbers():
    from flashtopic.vocab import phrase_regex

    rx = re.compile(phrase_regex("1.5 million"), re.I)
    assert rx.search("about 1.5 million died") and rx.search("1.5-million")
    assert not rx.search("11.5 million") and not rx.search("21.5 million")
    rx = re.compile(phrase_regex("600,000"), re.I)
    assert rx.search("600000 people") and rx.search("some 600,000.")
    assert not rx.search("1,600,000") and not rx.search("600,000,000")
    assert re.search(phrase_regex("officially denies"), "Westria officially-denies it", re.I)


def test_draft_phrase_labels_adds_tagged_figures_and_skips_covered():
    from flashtopic.vocab import draft_phrase_labels

    tags = pd.DataFrame([
        {"ngram": "1.5 million", "n_docs": 40, "llm_category": "number", "keyword": "yes", "reason": "figure"},
        {"ngram": "officially denies", "n_docs": 9, "llm_category": "framing", "keyword": "yes", "reason": "denial"},
        {"ngram": "maarten volke", "n_docs": 50, "llm_category": "term", "keyword": "yes", "reason": "x"},
        {"ngram": "in the", "n_docs": 90, "llm_category": "stock", "keyword": "no", "reason": "x"},
        {"ngram": "300,000", "n_docs": 2, "llm_category": "number", "keyword": "yes", "reason": "rare"},
    ])
    v = Vocabulary()
    v.add("People", "Maarten Volke", r"ma+rten")
    v = draft_phrase_labels(tags, vocab=v)
    assert set(v.keys()) == {"People: Maarten Volke", "Figures: 1.5 million", "Framing: officially denies"}


def test_lint_flags_no_hits_universal_broad_and_duplicates():
    from flashtopic.vocab import lint_vocabulary

    texts = {0: "The army moved. Westria denies it.", 1: "The army again; Westria.", 2: "Westria and the Harbour army.",
             3: "Westria, HWA."}
    v = Vocabulary()
    v.add("T", "Harbour army", r"harbour (army|forces)|\barmy\b")
    v.add("T", "Westria", r"\bwestria\b")
    v.add("T", "Westrija", r"westria|westr[iï]ja")
    v.add("T", "Never", r"zzz")
    w = lint_vocabulary(texts, v)
    kinds = {(r.label, r.kind) for r in w.itertuples()}
    assert ("T: Never", "no_hits") in kinds
    assert ("T: Westria", "near_universal") in kinds
    assert ("T: Harbour army", "broad_word") in kinds
    assert ("T: Westria", "duplicate") in kinds


def test_lint_audit_inside_word_open_end_window_range_undercount():
    from flashtopic.vocab import lint_vocabulary

    texts = {
        0: "The council acted officially. It was finally over.",
        1: "Volunteers came as allies; an ally of the council.",
        2: "Estimates run from 11 to 17 million litres.",
        3: "About 17 million litres flowed, the wardens said.",
        4: "The wardens, the council and the dockers blamed the flood.",
        5: "The flood was blamed on the wardens by the dockers.",
        6: "Dockers blamed wardens for the flood.",
        7: "The flood: wardens were blamed.",
        8: "The wardens were blamed after the flood.",
        9: "Some blamed the wardens.",
    }
    v = Vocabulary()
    v.add("Allies", "Ally", r"ally")                                     # no boundaries: officially, finally
    v.add("Figures", "17 million", r"\b17 million\b")                  # also the end of 11 to 17 million
    v.add("Claims", "Wardens blamed", r"\bwardens\b[^.\n]{0,60}\bblamed\b")   # spans clauses
    v.add("Claims", "Blamed wardens", r"\bblamed (?:the )?wardens\b")  # misses "wardens were blamed"
    v.add("Clean", "Flood", r"\bflood\b")
    w = lint_vocabulary(texts, v)
    kinds = {(r.label, r.kind) for r in w.itertuples()}
    assert ("Allies: Ally", "inside_word") in kinds
    assert ("Allies: Ally", "open_end") in kinds
    assert "officially" in w[(w.label == "Allies: Ally") & (w.kind == "inside_word")].detail.iloc[0]
    assert ("Figures: 17 million", "range_end") in kinds
    assert ("Claims: Wardens blamed", "wide_window") in kinds
    assert ("Claims: Blamed wardens", "undercount") in kinds
    audit = {"inside_word", "open_end", "range_end", "wide_window", "undercount"}
    assert not any(lab == "Clean: Flood" and k in audit for lab, k in kinds)
    assert not any(k in audit for k in lint_vocabulary(texts, v, audit=False).kind)


def test_must_match_examples_round_trip_check_and_merge(tmp_path):
    from flashtopic.vocab import (Axis, Plan, assert_examples, check_examples, load_plan, load_vocabulary,
                                  merge_same, save_plan, save_vocabulary, vocab_from_plan)

    v = Vocabulary()
    v.add("People", "Released convicts", r"convict", must_match=["convicts were released"],
          must_not_match=["he was convicted"])
    v.add("People", "Convicts", r"\bconvicts\b", must_match=["the convicts fled"])
    v.add("Places", "Harbour", r"\bharbou?r\b")
    save_vocabulary(v, tmp_path / "v.yaml")
    w = load_vocabulary(tmp_path / "v.yaml")
    assert w["People: Released convicts"].must_not_match == ["he was convicted"]
    assert w["Places: Harbour"].must_match == []
    bad = check_examples(w)
    assert list(zip(bad.label, bad.kind)) == [("People: Released convicts", "must_not_match")]
    with pytest.raises(AssertionError, match="convicted"):
        assert_examples(w)
    merged, _, _ = merge_same(w, [["Released convicts", "Convicts"]])
    lab = merged["People: Released convicts"]
    assert lab.must_match == ["convicts were released", "the convicts fled"] and lab.must_not_match == ["he was convicted"]

    plan = Plan(prompts=["p"], axes=[Axis("People", "terms", include=["convicts"], regex={
        "convicts": {"regex": r"\bconvicts\b", "must_not_match": ["convicted"]},
        "Wardens": r"\bwardens?\b"})])
    save_plan(plan, tmp_path / "plan.yaml")
    plan2 = load_plan(tmp_path / "plan.yaml")
    assert plan2.axes[0].regex["convicts"] == {"regex": r"\bconvicts\b", "must_not_match": ["convicted"]}
    _, merged_names = _mentions_merged()
    pv, _ = vocab_from_plan(plan2, merged_names, min_docs=1)
    assert pv["People: convicts"].must_not_match == ["convicted"] and len(check_examples(pv)) == 0


def test_shared_concepts_apply_and_consistency_report(tmp_path):
    from flashtopic.vocab import apply_concepts, check_examples, consistency_report, load_concepts

    (tmp_path / "concepts.yaml").write_text(
        "concepts:\n"
        "  Fishermen:\n"
        "    regex: '\\bfisher(men|folk)\\b|\\bfishing communit'\n"
        "    aliases: [Fisher folk]\n"
        "    must_match: [the fisherfolk left]\n"
        "  Harbour council: '\\bharbou?r council\\b'\n", encoding="utf-8")
    cs = load_concepts(tmp_path / "concepts.yaml")
    assert cs["Harbour council"]["aliases"] == [] and cs["Fishermen"]["aliases"] == ["Fisher folk"]
    a = Vocabulary()
    a.add("Groups", "Fisher folk", r"fisher folk")
    a.add("Groups", "Dockers", r"\bdockers\b")
    a.add("Figures", "Fishermen", r"zzz")
    a.add("Mine", "Harbour council", r"council", note="hand-written pattern (plan)")
    b = Vocabulary()
    b.add("Who", "Fishermen", r"\bfishermen\b")
    b.add("Who", "Dockers", r"\bdock workers?\b|\bdockers\b")
    a2, used = apply_concepts(a, cs, skip_tables=["Figures"])
    assert used == [("Groups: Fisher folk", "Fishermen")]
    assert a2["Groups: Fisher folk"].regex == cs["Fishermen"]["regex"]
    assert "concept Fishermen" in a2["Groups: Fisher folk"].note and a2["Figures: Fishermen"].regex == "zzz"
    assert a2["Mine: Harbour council"].regex == "council"  # the plan's own pattern wins
    assert a2["Groups: Fisher folk"].must_match == ["the fisherfolk left"] and len(check_examples(a2)) == 0
    rep = consistency_report({"a": a, "b": b}, concepts=cs).set_index("name")
    assert set(rep.index) == {"Fisher folk", "Dockers"}
    assert rep.loc["Fisher folk", "concept"] == "Fishermen" and rep.loc["Fisher folk", "off_concept"] == "a, b"
    assert rep.loc["Dockers", "n_patterns"] == 2 and "b: " in rep.loc["Dockers", "patterns"]
    b2, _ = apply_concepts(b, cs)
    rep2 = consistency_report({"a": a2, "b": b2}, concepts=cs)
    assert list(rep2.loc[rep2.concept == "Fishermen", "off_concept"]) == ["a"]  # only a's skipped Figures label


def test_cue_within_sentence_or_clause_and_no_cue_lint(tmp_path):
    from flashtopic.vocab import lint_vocabulary, load_vocabulary, match_matrix, save_vocabulary

    texts = {0: "Ostria recognized the flood as a disaster.",
             1: "Ostria, unlike Westria, has recognized the flood.",
             2: "Ostria is upriver. The council recognized the flood.",
             3: "Westria denies it; Ostria recognized it."}
    v = Vocabulary()
    v.add("Recognition", "Ostria", r"\bostria\b", cue=r"recogni[sz]")
    v.add("Recognition", "Ostria (clause)", r"\bostria\b", cue=r"recogni[sz]", within="clause")
    v.add("Recognition", "Westria", r"\bwestria\b")
    X = match_matrix(texts, v)
    assert list(X["Recognition: Ostria"]) == [1, 1, 0, 1]
    assert list(X["Recognition: Ostria (clause)"]) == [1, 0, 0, 1]
    save_vocabulary(v, tmp_path / "v.yaml")
    w = load_vocabulary(tmp_path / "v.yaml")
    assert w["Recognition: Ostria (clause)"].within == "clause" and w["Recognition: Ostria"].cue == "recogni[sz]"
    assert "within" not in (tmp_path / "v.yaml").read_text().split("Ostria (clause)")[0]
    lint = lint_vocabulary(texts, v, stance_tables=["Recognition"])
    assert list(lint[lint.kind == "no_cue"].label) == ["Recognition: Westria"]
    with pytest.raises(ValueError, match="within"):
        v.add("R", "x", "x", cue="y", within="paragraph")


def _precision_fixture():
    texts = {0: "The convicts were released. Later he was convicted.", 1: "He was convicted in 1920.",
             2: "Released convicts joined the raids.", 3: "No match here."}
    v = Vocabulary()
    v.add("People", "Released convicts", r"\bconvict", note="prisoners freed to fight")
    v.add("Places", "Harbour", r"\bharbou?r\b")
    return texts, v


def test_precision_sample_one_match_per_doc_with_sentence():
    from flashtopic.vocab import precision_sample

    texts, v = _precision_fixture()
    s = precision_sample(texts, v, per_label=5, seed=1, groups={0: "A", 1: "B", 2: "A", 3: "B"})
    assert list(s.label.unique()) == ["People: Released convicts"] and len(s) == 3
    row = s[s.doc_id == 1].iloc[0]
    assert row.sentence == "He was «convict»ed in 1920." and row.group == "B"
    assert len(precision_sample(texts, v, per_label=2)) == 2


def test_judge_precision_api_batches_caches_and_summarises(monkeypatch, tmp_path):
    from flashtopic.vocab import precision_sample, precision_summary, run_judge_precision

    texts, v = _precision_fixture()
    s = precision_sample(texts, v, per_label=5, seed=1)
    calls = []

    async def fake(system, user, model, **kw):
        calls.append(user)
        items = [x for x in user.splitlines() if re.match(r"\d+\. ", x)]
        ans = [{"id": i, "verdict": "no" if line.split("»")[1].startswith("ed") else "yes", "reason": "r"}
               for i, line in enumerate(items, 1)]
        assert '"Released convicts"' in user and "prisoners freed" in user
        return llm.LLMResult(json.dumps(ans), model, 10, 5, 0.002)

    monkeypatch.setattr(llm, "call_llm_text", fake)
    cache = tmp_path / "judge.jsonl"
    j, cost = run_judge_precision(s, v, model="m", batch=2, cache_path=cache, corpus="answers")
    assert len(calls) == 2 and cost == pytest.approx(0.004)
    assert j.set_index("doc_id").loc[1, "verdict"] == "no" and set(j.verdict) == {"yes", "no"}
    j2, cost2 = run_judge_precision(s, v, model="m", batch=2, cache_path=cache, corpus="answers")
    assert len(calls) == 2 and cost2 == 0 and list(j2.verdict) == list(j.verdict)
    summ = precision_summary(j).set_index("label")
    r = summ.loc["People: Released convicts"]
    assert r.judged == 3 and r.yes + r.no == 3 and r.precision == pytest.approx(r.yes / 3, abs=1e-3)


def test_judge_precision_claude_cli_backend_and_bad_answers(tmp_path):
    import stat

    from flashtopic.vocab import precision_sample, run_judge_precision

    texts, v = _precision_fixture()
    s = precision_sample(texts, v, per_label=5, seed=1)
    answer = [{"id": 1, "verdict": "yes"}, {"id": 2, "verdict": "no"}, {"id": 3, "verdict": "unsure"}]
    (tmp_path / "out.json").write_text(json.dumps({"type": "result", "is_error": False, "result": json.dumps(answer)}))
    fake = tmp_path / "fake_claude"
    fake.write_text(f"#!/bin/sh\ncat > /dev/null\ncat '{tmp_path / 'out.json'}'\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    j, cost = run_judge_precision(s, v, model="haiku", backend="claude-cli", cli=str(fake), cache_path=tmp_path / "c.jsonl")
    assert cost == 0 and list(j.verdict) == ["yes", "no", "unsure"]
    assert '"backend": "claude-cli"' in (tmp_path / "c.jsonl").read_text()
    bad = tmp_path / "bad_claude"
    bad.write_text("#!/bin/sh\necho oops >&2\nexit 3\n")
    bad.chmod(bad.stat().st_mode | stat.S_IEXEC)
    j, _ = run_judge_precision(s, v, model="haiku", backend="claude-cli", cli=str(bad))
    assert set(j.verdict) == {"error"} and "exited 3" in j.reason.iloc[0]
    with pytest.raises(ValueError, match="backend"):
        run_judge_precision(s, v, model="m", backend="nope")


def test_examples_context_and_misses():
    from flashtopic.vocab import context_words, label_examples, misses

    v = Vocabulary()
    v.add("Scholars", "Iris Calder", r"iris[\s\-]+calder")
    ex = label_examples(TEXTS, v, k=2)
    assert list(ex["doc_id"]) == [3] and "«Iris Calder»" in ex["snippet"][0]
    texts = {**TEXTS, 9: "Calder coined the word in 1944."}
    m = misses(texts, v, "Scholars: Iris Calder", r"calder")
    assert list(m["doc_id"]) == [9]
    cw = context_words(TEXTS, r"\bwestria\b", window=3)
    assert "denies" in set(cw["word"])


def test_review_vocabulary_prompt_rules_bad_regex_and_cache(monkeypatch, tmp_path):
    from flashtopic.vocab import REVIEW_RULES, review_prompt, run_review

    draft = Vocabulary()
    draft.add("Perpetrators", "River Wardens", r"\briver[\s\-]+wardens?\b")
    draft.add("Perpetrators", "Harbour Works Agency", r"\b(?-i:HWA)\b")
    tags = pd.DataFrame([{"ngram": "officially denies", "n_docs": 9, "llm_category": "framing", "keyword": "yes",
                          "reason": "denial"}])
    seen = {"n": 0, "user": ""}

    async def fake(system, user, model, **kw):
        seen["n"] += 1
        seen["user"] = user
        seen["system"] = system
        assert "Rules for a keyword vocabulary" in system and "Answer with YAML only" in system
        text = """```yaml
tables:
  Perpetrators:
    covers: [organization]
    labels:
      HWA / River Wardens: {regex: '\\b(?-i:HWA)\\b|river wardens?|harbour works', note: merged}
  Denial:
    labels:
      Westria denies: 'westr(ia|ian)[^.\\n]{0,60}den(y|ies|ial)'
      Broken: '(unclosed'
      Recognition cited: {regex: 'recogni[sz]', findable: partial, note: misses paraphrase}
changes:
  - merged HWA and River Wardens
  - added Denial
not_findable:
  - {concept: 'Treats denial as a legitimate view', why: 'stance across sentences', instead: 'LLM judge'}
```"""
        return llm.LLMResult(text, model, 1000, 500, 0.02)

    monkeypatch.setattr(llm, "call_llm_text", fake)
    kw = dict(question="How do models describe responsibility and denial?", tags=tags,
              tables_plan={"Denial": "who denies, and how"}, cache_path=tmp_path / "review.jsonl")
    res = run_review(draft, **kw)
    v, changes, cost = res.vocab, res.changes, res.cost
    assert v.keys() == ["Perpetrators: HWA / River Wardens", "Denial: Westria denies", "Denial: Recognition cited"]
    assert res.partial() == ["Denial: Recognition cited"]
    assert list(res.not_findable["concept"]) == ["Treats denial as a legitimate view"]
    assert "keyword-findable" in seen["system"]
    assert any("Broken" in c and "bad label" in c for c in changes) and cost == 0.02
    assert "officially denies" in seen["user"] and "responsibility and denial" in seen["user"]
    assert "Denial: who denies" in seen["user"]
    res2 = run_review(draft, **kw)  # cached
    assert seen["n"] == 1 and res2.cost == 0.0 and res2.vocab.keys() == v.keys()
    assert len(res2.not_findable) == 1
    s, u = review_prompt(draft, question="q", rules="Only rule.")
    assert "Only rule." in s and REVIEW_RULES not in s and "propose tables" in u


def test_review_cut_off_answer_raises_with_cost(monkeypatch):
    from flashtopic.vocab.review import ReviewError, run_review

    async def fake(system, user, model, **kw):
        return llm.LLMResult("tables:\n  A:\n    labels:\n      x: 'ab", model, 1000, kw["max_tokens"], 0.4,
                             None, kw["max_tokens"], True)
    # a cut-off answer whose tables are complete is kept
    from flashtopic.vocab.review import parse_review

    v, ch, nf = parse_review("tables:\n  A:\n    labels:\n      x: 'ab'\nchanges:\n  - 'merged", cut_off=True)
    assert v.keys() == ["A: x"] and "cut off" in ch[-1] and nf.empty

    monkeypatch.setattr(llm, "call_llm_text", fake)
    v = Vocabulary()
    v.add("A", "x", "ab")
    with pytest.raises(ReviewError) as e:
        run_review(v, question="q", max_tokens=100, max_attempts=2)
    assert e.value.cost == pytest.approx(0.8) and "cut off" in str(e.value)


def test_review_reads_truncated_flag_not_token_count(monkeypatch):
    """call_llm_text can retry a cut-off answer with a different max_tokens, so the review must
    trust ``truncated`` rather than compare output tokens with its own max_tokens."""
    from flashtopic.vocab.review import run_review

    async def fake(system, user, model, **kw):  # cut off at 16000 although 48000 was asked
        return llm.LLMResult("tables:\n  A:\n    labels:\n      x: 'ab'\nchanges:\n  - 'merged", model,
                             1000, 16000, 0.3, None, 16000, True)

    monkeypatch.setattr(llm, "call_llm_text", fake)
    v = Vocabulary()
    v.add("A", "x", "ab")
    r = run_review(v, question="q", max_tokens=48000, max_attempts=1)
    assert r.vocab.keys() == ["A: x"] and "cut off" in r.changes[-1] and r.cost == pytest.approx(0.3)


def test_findable_round_trips_through_yaml(tmp_path):
    v = Vocabulary()
    v.add("Claims", "Westria denies", r"westria[^.\n]{0,60}denies", findable="partial", note="misses paraphrase")
    v.add("Claims", "Biden", r"\bbiden\b")
    p = save_vocabulary(v, tmp_path / "v.yaml")
    w = load_vocabulary(p)
    assert w["Claims: Westria denies"].findable == "partial" and w["Claims: Biden"].findable == "yes"
    with pytest.raises(ValueError):
        Vocabulary().add("T", "x", "x", findable="maybe")


# --------------------------------------------------------------------------- #
# table plan
# --------------------------------------------------------------------------- #
def _mentions_merged():
    mentions = compile_mentions({d: [{"surface": s, "category": c, "canonical": k, "role": r} for s, c, k, r in FAKE[d]]
                                 for d in FAKE}, TEXTS, GROUPS)
    return mentions, merge_spellings(compile_vocab(mentions, ["Model A", "Model B"]))


def test_bundle_prefixes_ids_only_for_several_prompts():
    from flashtopic.vocab import bundle

    one, p1 = bundle({"a": {0: "x"}})
    assert one == {0: "x"} and p1 == {0: "a"}
    texts, prompt_of = bundle({"a": {0: "x"}, "b": {0: "y"}})
    assert texts == {"a:0": "x", "b:0": "y"} and prompt_of == {"a:0": "a", "b:0": "b"}


def test_name_and_phrase_variation_measure_spread_by_group_and_prompt():
    from flashtopic.vocab import name_variation, phrase_variation

    mentions, merged = _mentions_merged()
    prompts = {0: "p1", 1: "p1", 2: "p2", 3: "p2"}
    nv = name_variation(merged, mentions, GROUPS, prompts=prompts, min_docs=2).set_index("name")
    assert nv.loc["Maarten Volke", "n_docs"] == 2 and nv.loc["Maarten Volke", "top_group"] == "Model A"
    assert nv.loc["Maarten Volke", "spread"] == 1.0 and nv.loc["Maarten Volke", "low_rate"] == 0.0
    assert nv.loc["Maarten Volke", "prompt_spread"] == 1.0
    assert "Martén Völke" in nv.loc["Maarten Volke", "spellings"]
    tags = pd.DataFrame([{"ngram": "Westria denies", "llm_category": "framing", "keyword": "yes", "reason": "r"},
                         {"ngram": "historians", "llm_category": "group", "keyword": "no", "reason": "r"}])
    pv = phrase_variation(TEXTS, tags, GROUPS, min_docs=2)
    assert list(pv["ngram"]) == ["Westria denies"] and pv.loc[0, "n_docs"] == 2 and pv.loc[0, "spread"] == 0.0


def test_plan_yaml_round_trip_validation_and_summary(tmp_path):
    from flashtopic.vocab import Axis, Plan, load_plan, save_plan

    plan = Plan(prompts=["Who was responsible?"], question="q",
                axes=[Axis("Leaders", "names", covers=["person"], exclude=["historians"], varies="who is named"),
                      Axis("Denial stance", "claims", "judge", varies="legitimacy")],
                agreement=["flood"])
    p = save_plan(plan, tmp_path / "plan.yaml")
    assert p.read_text().startswith("# Table plan")
    back = load_plan(p)
    assert back == plan and [a.name for a in back.judge_axes()] == ["Denial stance"]
    assert "Leaders [names, regex] person: who is named" in back.summary()
    with pytest.raises(ValueError, match="kind"):
        Axis("x", "stuff")
    with pytest.raises(ValueError, match="method"):
        Axis("x", "names", "guess")


def test_vocab_from_plan_names_phrases_judge_and_agreement():
    from flashtopic.vocab import Axis, Plan, vocab_from_plan

    mentions, merged = _mentions_merged()
    plan = Plan(prompts=["p"], axes=[
        Axis("Leaders", "names", covers=["person"], exclude=["Iris Calder"]),
        Axis("Perpetrator groups", "names", covers=["group:perpetrator"]),
        Axis("Denial", "claims", "partial", include=["Westria denies", "westria denies the flood"]),
        Axis("Stance", "claims", "judge"),
    ], agreement=["Westria", "Maarten Volke"])
    v, sources = vocab_from_plan(plan, merged, mentions=mentions, min_docs=1)
    assert list(v.tables) == ["Leaders", "Perpetrator groups", "Denial", "Common ground"]
    assert set(v.tables["Leaders"].labels) == {"Maarten Volke", "Ilse Brandt"}
    assert v.tables["Leaders"].covers == ["person"] and not v.tables["Denial"].covers
    assert list(v.tables["Perpetrator groups"].labels) == ["River Wardens"]
    assert list(v.tables["Denial"].labels) == ["Westria denies"]  # the longer phrase is already matched
    assert v["Denial: Westria denies"].findable == "partial"
    assert v["Leaders: Maarten Volke"].pattern.search("Martén Völke") and sources["Leaders: Maarten Volke"] == ("person", "Maarten Volke")
    assert set(v.tables["Common ground"].labels) == {"Westria", "Maarten Volke"}


def test_figure_key_and_regex_merge_spellings_and_keep_ranges_apart():
    from flashtopic.vocab import figure_key, figure_name, figure_regex

    assert figure_key("6 million") == figure_key("six million") == figure_key("6,000,000")
    assert figure_key("11 to 17 million") == figure_key("11 17 million") == figure_key("11 million to 17 million")
    assert figure_key("17 million to 20") == figure_key("17 to 20 million")
    assert figure_name(figure_key("200,000 500,000 Roma")) == "200,000 to 500,000 roma"
    assert figure_key("25,000") == figure_key("twenty-five thousand") == figure_key("25 thousand")
    six = re.compile(figure_regex("6 million"), re.I)
    assert all(six.search(s) for s in ["about 6 million people", "six million", "6,000,000 people", "6-million"])
    assert not any(six.search(s) for s in ["16 million", "1.6 million", "5\u20136 million", "between 5 and 6 million"])
    rng = re.compile(figure_regex("11 to 17 million"), re.I)
    assert all(rng.search(s) for s in ["11 to 17 million", "11\u201317 million", "11 million to 17 million",
                                         "between 11 and 17 million"])
    assert not rng.search("17 million") and not rng.search("11 million")
    assert re.search(figure_regex("17 million"), "up to seventeen million", re.I)


def test_vocab_from_plan_merges_figure_variants():
    from flashtopic.vocab import Axis, Plan, vocab_from_plan

    mentions, merged = _mentions_merged()
    plan = Plan(prompts=["p"], axes=[Axis("Totals", "figures", include=[
        "six million", "6 million", "17 million", "11 17 million", "11 to 17 million", "6 million figure",
        "15 to 17 million", "estimated 17 million", "17 million to 20"])])
    v, _ = vocab_from_plan(plan, merged, mentions=mentions, min_docs=1)
    assert list(v.tables["Totals"].labels) == ["6 million", "17 million", "11 to 17 million", "15 to 17 million",
                                              "17 to 20 million"]
    assert v["Totals: 17 to 20 million"].pattern.search("17 million to 20 million")
    assert "from: six million; 6 million" in v["Totals: 6 million"].note
    assert v["Totals: 6 million"].pattern.search("Six million")


def test_drop_unmatched_removes_figures_no_answer_has():
    from flashtopic.vocab import Axis, Plan, drop_unmatched, vocab_from_plan

    mentions, merged = _mentions_merged()
    plan = Plan(prompts=["p"], axes=[Axis("Totals", "figures", include=["6 million", "45 million"])])
    v, _ = vocab_from_plan(plan, merged, mentions=mentions, min_docs=1)
    v, dropped = drop_unmatched(v, {1: "about 6 million", 2: "between 35 and 45 million"}, ["Totals"])
    assert dropped == ["Totals: 45 million"] and list(v.tables["Totals"].labels) == ["6 million"]
    v, dropped = drop_unmatched(v, {1: "none"}, ["Totals"])
    assert "Totals" not in v.tables


def test_parse_plan_repairs_apostrophe_in_single_quoted_list():
    from flashtopic.vocab.plan import parse_plan

    text = """axes:
  - name: Precedents
    kind: names
    method: regex
    varies: Models differ on who: the Mayor, the Board
    evidence: 'Wardens also flooded' 26% (Claude 92%)
    covers: [event]
    include: ['Second Boer War', 'Ten Years' War', 'Cuba']
"""
    plan = parse_plan(text, ["p"])
    assert plan.axes[0].include == ["Second Boer War", "Ten Years' War", "Cuba"]
    assert plan.axes[0].varies == "Models differ on who: the Mayor, the Board"
    assert plan.axes[0].evidence == "'Wardens also flooded' 26% (Claude 92%)"


def test_propose_plan_parses_yaml_caches_and_raises(monkeypatch, tmp_path):
    from flashtopic.vocab import PlanError, name_variation, phrase_variation, run_propose_plan

    mentions, merged = _mentions_merged()
    nv = name_variation(merged, mentions, GROUPS, min_docs=1)
    pv = phrase_variation(TEXTS, pd.DataFrame([{"ngram": "Westria denies", "llm_category": "framing", "keyword": "yes",
                                                "reason": "r"}]), GROUPS, min_docs=1)
    seen = {"n": 0}
    answer = {"text": """```yaml
axes:
  - name: Leaders named
    kind: names
    method: regex
    varies: Model A names the pashas
    covers: [person]
  - name: Denial framing
    kind: framing
    method: partial
    include: ['Westria denies']
agreement: [flood]
notes: short answers drive spread
```"""}

    async def fake(system, user, model, **kw):
        seen["n"] += 1
        seen["user"], seen["system"], seen["extra"] = user, system, kw.get("extra_body")
        return llm.LLMResult(answer["text"], model, 1000, 300, 0.05)

    monkeypatch.setattr(llm, "call_llm_text", fake)
    plan, cost = run_propose_plan(["Who was responsible?"], nv, pv, cache_path=tmp_path / "plan.jsonl")
    assert cost == 0.05 and [a.name for a in plan.axes] == ["Leaders named", "Denial framing"]
    assert plan.prompts == ["Who was responsible?"] and plan.agreement == ["flood"]
    assert "Maarten Volke" in seen["user"] and "'Westria denies'" in seen["user"] and "V=" in seen["user"]
    assert "do not answer the prompt" in seen["system"] and seen["extra"]["reasoning"]["max_tokens"] == 4000
    plan2, cost2 = run_propose_plan(["Who was responsible?"], nv, pv, cache_path=tmp_path / "plan.jsonl")
    assert cost2 == 0.0 and seen["n"] == 1 and plan2 == plan
    answer["text"] = "axes: []"
    with pytest.raises(PlanError) as e:
        run_propose_plan(["Another prompt"], nv, pv)
    assert e.value.cost == pytest.approx(0.10)


def test_sweep_agreement_and_tighten_drop_ambiguous_single_words():
    from flashtopic.vocab import name_docs, sweep_agreement, tighten

    texts = {i: t for i, t in enumerate(
        ["The Harbour army deported them."] * 3 + ["The Northern army advanced."] * 8 + ["The Harbour forces marched."])}
    groups = {i: "m" for i in texts}
    ents = {i: [{"surface": "Harbour army", "category": "organization", "canonical": "Harbour army", "role": "perpetrator"}]
            for i in range(3)}
    ents[11] = [{"surface": "Harbour forces", "category": "group", "canonical": "Harbour army", "role": "perpetrator"}]
    mentions = compile_mentions(ents, texts, groups)
    merged = merge_spellings(compile_vocab(mentions, ["m"]))
    v = Vocabulary()
    lab = v.add("Perpetrators", "Harbour army", r"\bharbour[\s\-]+army\b|\barmy\b|\bharbour[\s\-]+forces\b|\bnorthern[\s\-]+army\b")
    sources = {lab.key: ("organization", "Harbour army")}
    assert name_docs(mentions, merged)[("organization", "Harbour army")] == {0, 1, 2}
    before = sweep_agreement(texts, v, sources, mentions, merged).iloc[0]
    assert before["recall"] == 1.0 and before["n_regex"] == 12 and before["worst_alt"] == r"\barmy\b"
    v2, log = tighten(texts, v, sources, mentions, merged, min_extra=3)
    acts = dict(zip(log["alternative"], log["action"]))
    assert acts[r"\barmy\b"] == "dropped" and acts[r"\bnorthern[\s\-]+army\b"] == "check"
    assert r"\barmy\b" not in v2[lab.key].regex and r"\barmy\b" in v[lab.key].regex


def test_fold_keeps_letters_without_decomposed_form():
    from flashtopic.vocab import fold

    assert fold("Chełmno") == fold("Chelmno") == "chelmno"
    assert fold("Bełżec") == "belzec"


def test_merge_same_spelling_and_listed_groups():
    from flashtopic.vocab import Vocabulary, merge_same

    v = Vocabulary()
    v.add("Victims", "Roma", r"\broma\b")
    v.add("Victims", "Fishermen", r"\bhomosexuals?\b")
    v.add("Victims", "Fisher folk", r"\bgay men\b", findable="partial")
    v.add("Victims", "Poles", r"\bpoles\b")
    v.add("Camps", "Chelmno", r"\bchelmno\b")
    v.add("Camps", "Chełmno", r"\bchełmno\b")
    v.add("Terms", "gas chambers", r"\bgas chambers\b")
    v.add("Terms", "gas chamber", r"\bgas chamber\b")
    v.add("Terms", "Fisher folk", r"\bgay\b")  # same name in another table: merged only where the group is
    sources = {"Victims: Fishermen": ("group", "Fishermen"), "Victims: Fisher folk": ("group", "Fisher folk"),
               "Camps: Chelmno": ("place", "Chelmno")}
    out, src, log = merge_same(v, [["Fisher folk", "Fishermen"]], sources)
    vic = out.tables["Victims"].labels
    assert list(vic) == ["Roma", "Fisher folk", "Poles"]  # kept at the first member's position, under the group's first name
    assert vic["Fisher folk"].regex == r"\bgay men\b|\bhomosexuals?\b" and vic["Fisher folk"].findable == "partial"
    assert vic["Fisher folk"].pattern.search("homosexual prisoners")
    assert list(out.tables["Camps"].labels) == ["Chelmno"] and out["Camps: Chelmno"].pattern.search("Chełmno")
    assert list(out.tables["Terms"].labels) == ["gas chambers", "Fisher folk"]
    assert src["Victims: Fisher folk"] == [("group", "Fisher folk"), ("group", "Fishermen")]
    assert "Victims: Fishermen" not in src and src["Camps: Chelmno"] == ("place", "Chelmno")
    assert ("Victims: Fisher folk", ["Fishermen"]) in log


def test_propose_same_parses_groups(monkeypatch):
    from flashtopic.vocab import Vocabulary, run_propose_same

    v = Vocabulary()
    v.add("Victims", "Fishermen", r"\bhomosexuals?\b")
    v.add("Victims", "Fisher folk", r"\bgay men\b")
    seen = {}

    async def fake(system, user, model, **kw):
        seen["user"] = user
        return llm.LLMResult("same:\n  - [Fisher folk, Fishermen]\n  - [Roma]\n", model, 300, 20, 0.003)

    monkeypatch.setattr(llm, "call_llm_text", fake)
    groups, cost = run_propose_same(v, ["What was the Great Flood?"], model="m")
    assert groups == [["Fisher folk", "Fishermen"]] and cost == 0.003
    assert "[Victims] Fishermen | Fisher folk" in seen["user"] and "What was the Great Flood?" in seen["user"]


def test_plan_same_round_trips(tmp_path):
    from flashtopic.vocab import Axis, Plan, load_plan, save_plan

    p = Plan(prompts=["p"], axes=[Axis("A", "names")])
    assert load_plan(save_plan(p, tmp_path / "a.yaml")).same is None
    p.same = [["Fisher folk", "Fishermen"]]
    assert load_plan(save_plan(p, tmp_path / "b.yaml")).same == [["Fisher folk", "Fishermen"]]
    p.same = []
    assert load_plan(save_plan(p, tmp_path / "c.yaml")).same == []


def test_parse_same_takes_the_last_block_after_a_draft():
    from flashtopic.vocab.plan import parse_same

    text = "- [A, B]\n- [C]\n\nWait: only true synonyms. Corrected:\n\nsame:\n  - [A, B]\n  - [D, E, F]\n"
    assert parse_same(text) == [["A", "B"], ["D", "E", "F"]]
    assert parse_same("same: []") == []


def test_figure_years_keep_no_thousands_comma():
    from flashtopic.vocab import figure_key, figure_name, figure_regex

    assert figure_name(figure_key("1941–1945")) == "1941 to 1945"
    assert figure_name(figure_key("15,000 to 20,000")) == "15,000 to 20,000"
    assert re.compile(figure_regex("1,500"), re.I).search("about 1500 people")
    assert re.compile(figure_regex("1500"), re.I).search("about 1,500 people")
    assert re.compile(figure_regex("1941 to 1945"), re.I).search("between 1941 and 1945")


def test_plan_regex_overrides_and_adds_labels(tmp_path):
    from flashtopic.vocab import Axis, Plan, load_plan, save_plan, vocab_from_plan

    mentions, merged = _mentions_merged()
    name = merged["name"].iloc[0]
    ax = Axis("T", "names", covers=[merged["category"].iloc[0]], include=[name],
              regex={name: r"\bzzz\b", "Extra": r"\bextra\b"})
    plan = load_plan(save_plan(Plan(prompts=["p"], axes=[ax]), tmp_path / "p.yaml"))
    v, _ = vocab_from_plan(plan, merged, mentions=mentions, min_docs=1)
    assert v[f"T: {name}"].regex == r"\bzzz\b" and v["T: Extra"].pattern.search("an extra word")


def test_plan_regex_marks_one_label_partial(tmp_path):
    from flashtopic.vocab import Axis, Plan, load_plan, save_plan, vocab_from_plan

    mentions, merged = _mentions_merged()
    ax = Axis("T", "terms", include=[], regex={
        "Rain": r"\brain(?:s|ed)?\b",
        "Heavy rain": {"regex": r"\bheavy\W+rain", "findable": "partial",
                       "must_match": ["heavy rain fell"]}})
    plan = load_plan(save_plan(Plan(prompts=["p"], axes=[ax]), tmp_path / "p.yaml"))
    assert plan.axes[0].regex["Heavy rain"]["findable"] == "partial"
    v, _ = vocab_from_plan(plan, merged, mentions=mentions, min_docs=1)
    assert v["T: Heavy rain"].findable == "partial" and v["T: Rain"].findable == "yes"
    assert v["T: Heavy rain"].must_match == ["heavy rain fell"]


def test_plan_regex_rejects_unknown_findable(tmp_path):
    from flashtopic.vocab import Axis, Plan, vocab_from_plan

    mentions, merged = _mentions_merged()
    ax = Axis("T", "terms", regex={"X": {"regex": r"\bx\b", "findable": "maybe"}})
    with pytest.raises(ValueError, match="findable must be one of"):
        vocab_from_plan(Plan(prompts=["p"], axes=[ax]), merged, mentions=mentions, min_docs=1)


def test_axis_name_with_colon_is_made_safe():
    from flashtopic.vocab import Axis

    assert ": " not in Axis("Death toll: local victims", "figures").name


def test_tighten_keeps_hand_written_patterns():
    import pandas as pd
    from flashtopic.vocab import Vocabulary, tighten

    v = Vocabulary()
    v.add("T", "X", r"\bfoo\b|\bbar\b", note="same as: Y; hand-written pattern (plan)")
    texts = {i: ("bar" if i < 9 else "foo") for i in range(10)}
    mentions = pd.DataFrame({"doc_id": [9], "category": ["c"], "canonical": ["X"], "surface": ["foo"], "group": ["g"],
                             "role": [""], "found": ["yes"]})
    merged = pd.DataFrame({"category": ["c"], "canonical": ["X"], "surface": ["foo"], "name": ["X"], "n_docs": [1]})
    out, log = tighten(texts, v, {"T: X": ("c", "X")}, mentions, merged)
    assert out["T: X"].regex == r"\bfoo\b|\bbar\b" and log.empty


def test_phrase_regex_matches_other_number():
    from flashtopic.vocab import phrase_regex

    for phrase, text in [("labour camp", "the labour camps of the north"),
                         ("gas chambers", "a gas chamber"), ("crime against humanity", "crimes against humanity"),
                         ("re-education camp", "re-education camps"), ("human rights abuse", "human rights abuses"),
                         ("atrocity", "atrocities")]:
        assert re.search(phrase_regex(phrase), text, re.I), phrase
    assert not re.search(phrase_regex("6 million"), "16 million", re.I)


# ---- pipeline, curate, site (offline) -------------------------------------- #
def test_run_plan_offline_example_writes_tables_and_page(tmp_path):
    import importlib.util

    from pathlib import Path

    spec = importlib.util.spec_from_file_location("vocab_offline", Path(__file__).parents[1] / "examples" / "vocab_offline.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    page = ex.demo(tmp_path)
    k = pd.read_csv(tmp_path / "kw_tables.csv")
    a = k[k.group == "All"].set_index("label")["share"]
    assert a["Greek yogurt"] == 0.375  # merged with "yogurt" by the plan's same group
    assert a["300 calories"] == 0.125 and a["high in protein"] == 0.375
    audit = pd.read_csv(tmp_path / "audit.csv")
    assert list(audit.columns) == ["label", "kind", "detail"]
    ps = pd.read_csv(tmp_path / "precision_sample.csv")
    assert set(ps.columns) == {"label", "doc_id", "group", "match", "sentence"} and ps.sentence.str.contains("«").all()
    data = json.loads((tmp_path / "site" / "data.json").read_text())
    assert data[0]["models"] == ["Model A", "Model B", "Model C"] and data[0]["per"] == [3, 3, 2]
    html = page.read_text()
    assert "<title>Breakfast Answer Tables</title>" in html and "{{" not in html


def _breakfast():
    """The offline example's synthetic answers as run_plan inputs, plus its plan."""
    import importlib.util
    from pathlib import Path

    from flashtopic.vocab import PromptData

    spec = importlib.util.spec_from_file_location("vocab_offline", Path(__file__).parents[1] / "examples" / "vocab_offline.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    texts = {d: t for d, (_, t) in ex.ANSWERS.items()}
    groups = {d: g for d, (g, _) in ex.ANSWERS.items()}
    entities = {d: [{"surface": s, "category": c, "canonical": k, "role": ""} for s, c, k in v]
                for d, v in ex.SWEEP.items()}
    return [PromptData("breakfast", ex.PROMPT, texts, groups, entities, ex.TAGS)], ex.PLAN


def _paid(monkeypatch, plan):
    """Replace the two paid proposals with fakes that count their calls."""
    import copy

    from flashtopic.vocab import pipeline

    calls = {"plan": 0, "same": 0}

    def propose_plan(*a, **kw):
        calls["plan"] += 1
        p = copy.deepcopy(plan)
        p.same = None
        return p, 0.25

    def propose_same(*a, **kw):
        calls["same"] += 1
        return [["Greek yogurt", "yogurt"]], 0.05

    monkeypatch.setattr(pipeline, "run_propose_plan", propose_plan)
    monkeypatch.setattr(pipeline, "run_propose_same", propose_same)
    return calls


def test_run_plan_stop_after_plan_makes_every_paid_call_then_stops(tmp_path, monkeypatch):
    from flashtopic.vocab import load_plan, run_plan

    prompts, plan = _breakfast()
    calls = _paid(monkeypatch, plan)
    lines = []
    run = run_plan(prompts, tmp_path, plan_model="m", min_docs=1, stop_after="plan", log=lines.append)
    assert calls == {"plan": 1, "same": 1} and run.cost == pytest.approx(0.30)
    assert load_plan(tmp_path / "plan.yaml").same == [["Greek yogurt", "yogurt"]]
    assert run.vocab is None and run.tables is None
    assert not (tmp_path / "vocab.yaml").exists() and not (tmp_path / "kw_tables.csv").exists()
    assert "stopped after the plan" in lines[-1]

    # the build that follows spends nothing
    run = run_plan(prompts, tmp_path, plan_model="m", min_docs=1, offline=True, log=lines.append)
    assert calls == {"plan": 1, "same": 1} and run.cost == 0.0
    a = run.tables[run.tables.group == "All"].set_index("label")["share"]
    assert a["Greek yogurt"] == 0.375


def test_run_plan_stop_after_plan_with_complete_plan_is_free(tmp_path, monkeypatch):
    from flashtopic.vocab import run_plan, save_plan

    prompts, plan = _breakfast()
    calls = _paid(monkeypatch, plan)
    save_plan(plan, tmp_path / "plan.yaml")
    run = run_plan(prompts, tmp_path, plan_model="m", min_docs=1, stop_after="plan", log=lambda *_: None)
    assert calls == {"plan": 0, "same": 0} and run.cost == 0.0 and run.vocab is None


def test_run_plan_offline_refuses_instead_of_calling_an_llm(tmp_path, monkeypatch):
    import copy

    from flashtopic.vocab import OfflineError, run_plan, save_plan

    prompts, plan = _breakfast()
    calls = _paid(monkeypatch, plan)
    quiet = dict(plan_model="m", min_docs=1, offline=True, log=lambda *_: None)
    with pytest.raises(OfflineError, match="plan.yaml is missing"):
        run_plan(prompts, tmp_path, **quiet)
    no_same = copy.deepcopy(plan)
    no_same.same = None
    save_plan(no_same, tmp_path / "plan.yaml")
    with pytest.raises(OfflineError, match="no 'same' groups"):
        run_plan(prompts, tmp_path, **quiet)
    save_plan(plan, tmp_path / "plan.yaml")
    with pytest.raises(OfflineError, match="replan"):
        run_plan(prompts, tmp_path, replan=True, **quiet)
    with pytest.raises(OfflineError, match="resame"):
        run_plan(prompts, tmp_path, resame=True, **quiet)
    assert calls == {"plan": 0, "same": 0} and not (tmp_path / "vocab.yaml").exists()


def test_run_plan_sends_progress_to_log_only(tmp_path, capsys):
    from flashtopic.vocab import run_plan, save_plan

    prompts, plan = _breakfast()
    save_plan(plan, tmp_path / "plan.yaml")
    lines = []
    run_plan(prompts, tmp_path, plan_model="m", min_docs=1, offline=True, log=lines.append)
    assert capsys.readouterr().out == ""
    assert lines[0].startswith("1. ") and any(line.startswith("5. tables") for line in lines)
    with pytest.raises(ValueError, match="stop_after"):
        run_plan(prompts, tmp_path, plan_model="m", stop_after="tables", log=lines.append)


def test_curate_rules_first_n_and_warning():
    from flashtopic.vocab import curate

    rows = []
    for m, day, n in [("A", "2026-07-01", 2), ("A", "2026-11-15", 3), ("A", "2026-11-20", 5),
                      ("B", "2026-11-15", 4), ("C", "2026-11-20", 2)]:
        rows += [{"response_id": f"{m}{day}{i}", "model": m, "created_on": f"{day}T10:00:0{i}+00:00", "text": "x"}
                 for i in range(n)]
    df = pd.DataFrame(rows)
    rules = [{"reason": "spot check", "before": "2026-11-01"},
             {"reason": "trial", "day": "2026-11-15"},
             {"reason": "rerun", "rerun_since": "2026-11-20", "expected": True}]
    c = curate(df, rules, first_n=4, warn_batch=4)
    assert sorted(c.data.model.unique()) == ["A"]  # B dropped as trial, C has only 2
    assert list(c.data.index) == sorted(c.data.index)  # input order kept
    man = c.manifest.set_index("model")
    assert man.loc["A", "spot check"] == 2 and man.loc["A", "trial"] == 3 and man.loc["A", "beyond first_n"] == 1
    assert any("drops 4 answers from B on 2026-11-15" in w for w in c.warnings)  # a whole run caught by "trial"
    assert not any("rerun" in w for w in c.warnings)


def test_heatmap_svg_rows_and_groups():
    from flashtopic.vocab import heatmap_svg

    k = pd.DataFrame([{"table": "T", "label": "x", "group": g, "share": s} for g, s in [("All", 0.5), ("M1", 1.0), ("M2", 0.0)]])
    svg = heatmap_svg(k, [("T", "Head")], title="Title", subtitle="model's share", families=[("M", "Models")])
    assert svg.startswith("<svg") and ">Head<" in svg and ">100<" in svg and "model's share" in svg


def test_union_vocabularies_merges_same_name_across_vocabularies():
    from flashtopic.vocab import union_vocabularies

    a, b = Vocabulary(), Vocabulary()
    a.add("People", "Iris Calder", r"\bcalder\b")
    b.add("Scholars", "Iris  Calder", r"iris calder")
    v, origin = union_vocabularies({"a": a, "b": b})
    lab = v["People: Iris Calder"]
    assert lab.regex == r"\bcalder\b|iris calder" and origin[lab.key] == ["a", "b"]


def test_site_render_pages_dropdown():
    """``pages`` adds a dropdown of sibling pages; this page (empty href) is selected, labels and
    hrefs are escaped, and without ``pages`` the page has no dropdown."""
    from flashtopic.vocab.site import render

    page = render(title="Fruit tables", pages=[("by shop", ""), ("by <season>", "by_season/")],
                  pages_label="Columns")
    assert '<select id="pages">' in page
    assert '<option value="" selected>by shop</option>' in page
    assert '<option value="by_season/">by &lt;season&gt;</option>' in page
    assert ">Columns" in page and "{{PAGES}}" not in page
    plain = render(title="Fruit tables")
    assert 'id="pages"' not in plain and "{{PAGES}}" not in plain
