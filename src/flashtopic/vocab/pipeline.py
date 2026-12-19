"""The table-plan pipeline in one call: answers → sweep and n-gram tags → plan → vocabulary → tables.

Generic: every corpus-specific choice (what the answers are about, sweep roles, model families,
which models and keys to use) is an argument. A project keeps its own runner that loads its data
and calls :func:`run_plan`.

1. :func:`sweep_and_tag` — the LLM entity sweep and n-gram tags of a sample of answers, cached in
   ``cache_dir`` (``entities_raw.jsonl``, ``ngram_tags.jsonl``), so a rerun costs nothing.
2. :func:`run_plan` — variation tables, the plan (``plan.yaml``, proposed once by an LLM, then
   used as it stands and edited by hand), the vocabulary (merged, tightened against the sweep),
   and shares by group (and by prompt for a bundle). Writes, in ``out``:
   ``names_variation.csv``, ``phrases_variation.csv``, ``plan.yaml``, ``vocab.yaml``,
   ``tighten_log.csv``, ``label_checks.csv``, ``kw_tables.csv``, ``audit.csv`` (the
   :func:`~flashtopic.vocab.checks.lint_vocabulary` warnings on all answers, after any failed
   ``must_match`` / ``must_not_match`` examples) and
   ``precision_sample.csv`` (random matches per label in their sentence, for a hand check or
   :func:`~flashtopic.vocab.precision.judge_precision`) and ``judge_axes.yaml`` if any axis
   needs a judge.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import pandas as pd

from flashtopic.vocab.checks import check_examples, lint_vocabulary, sweep_agreement, tighten
from flashtopic.vocab.draft import merge_spellings
from flashtopic.vocab.match import match_matrix, shares
from flashtopic.vocab.ngrams import ngram_table, sweep_match
from flashtopic.vocab.plan import (
    Plan,
    PlanError,
    apply_concepts,
    bundle,
    drop_unmatched,
    example_answers,
    load_plan,
    merge_same,
    name_variation,
    phrase_variation,
    run_propose_plan,
    run_propose_same,
    save_plan,
    vocab_from_plan,
)
from flashtopic.vocab.precision import precision_sample
from flashtopic.vocab.report import order_groups
from flashtopic.vocab.sweep import compile_mentions, compile_vocab, run_sweep
from flashtopic.vocab.tag import run_tag
from flashtopic.vocab.vocabulary import Vocabulary, save_vocabulary

TAG_COLS = ["ngram", "llm_category", "keyword", "reason"]


class OfflineError(RuntimeError):
    """``run_plan(offline=True)`` needed an LLM call: the plan or its 'same' groups are missing."""


@dataclass
class PromptData:
    """One prompt's answers. ``texts``/``groups`` are every answer counted in the tables;
    ``entities`` (sweep results) and ``tags`` (tagged n-grams) cover the swept sample, whose ids
    are the keys of ``entities``."""

    name: str
    prompt: str
    texts: dict
    groups: dict
    entities: dict
    tags: pd.DataFrame


@dataclass
class PlanRun:
    plan: Plan | None
    vocab: Vocabulary | None = None
    tables: pd.DataFrame | None = None
    cost: float = 0.0
    merged: list = field(default_factory=list)  # [(label key, [merged names])]
    audit: pd.DataFrame | None = None  # lint_vocabulary warnings, also in audit.csv
    error: str = ""  # why a paid step (the plan, the 'same' groups) failed, if one did


def per_model_sample(rows: Sequence[Mapping], *, per_model: int, sample_per_model: int,
                     min_answers: int = 0) -> tuple[dict, dict, dict]:
    """From rows with ``doc_idx``, ``model``, ``text`` (in order): each model's first
    ``per_model`` non-empty answers (models with fewer than ``min_answers`` rows left out).
    Returns (texts, groups, sample texts: the first ``sample_per_model`` of those per model)."""
    counts = Counter(r["model"] for r in rows)
    seen: Counter = Counter()
    texts, groups, sample = {}, {}, {}
    for r in rows:
        m = r["model"]
        if counts[m] >= min_answers and seen[m] < per_model and (r.get("text") or "").strip():
            seen[m] += 1
            texts[r["doc_idx"]], groups[r["doc_idx"]] = r["text"], m
            if seen[m] <= sample_per_model:
                sample[r["doc_idx"]] = r["text"]
    return texts, groups, sample


def sweep_and_tag(sample: Mapping, groups: Mapping, *, corpus_topic: str, model: str, cache_dir: str | Path,
                  roles: Sequence[str] = (), categories: Mapping[str, str] | None = None, tag_top: int = 2000,
                  log: Callable = print, on_cost: Callable[[str, float], None] | None = None,
                  ) -> tuple[dict, pd.DataFrame, float]:
    """Sweep and tag ``sample`` (cached in ``cache_dir``). Returns (entities, tags, cost).
    The cache is keyed by the prompt, so changing ``corpus_topic``, ``roles`` or ``categories``
    sweeps again (and costs money). ``on_cost(part, usd)`` is called as each part finishes
    (``"sweep"``, then ``"tag"``), so a failure in the tagging doesn't lose the sweep's spend."""
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    res = run_sweep(sample, corpus_topic=corpus_topic, roles=tuple(roles), categories=categories, model=model,
                    cache_path=d / "entities_raw.jsonl")
    if on_cost:
        on_cost("sweep", res.cost)
    if res.failed:
        log(f"   sweep: {len(res.failed)} answers failed (rerun to retry); first: {res.failed[0][1][:200]}")
        if len(res.failed) == len(sample):
            raise RuntimeError(f"every sweep call failed; stopping before the n-gram tags; first: {res.failed[0][1]}")
    g = {k: groups[k] for k in sample}
    mentions = compile_mentions(res.entities, sample, g)
    ng = sweep_match(ngram_table(sample, g, min_docs=3), compile_vocab(mentions))
    tags, tcost = run_tag(ng, sample, corpus_topic=corpus_topic, model=model, top=tag_top,
                          cache_path=d / "ngram_tags.jsonl")
    if on_cost:
        on_cost("tag", tcost)
    tags.to_csv(d / "keyword_candidates.csv", index=False)
    log(f"   {d.name}: {len(sample)} swept ({res.asked} new, ${res.cost:.3f}); {len(tags)} n-grams tagged (${tcost:.3f})")
    return res.entities, tags[TAG_COLS], res.cost + tcost


def count_vocabulary(
    texts: Mapping[str, Mapping],
    groups: Mapping[str, Mapping],
    vocab: Vocabulary,
    out: str | Path,
    *,
    group_order: Sequence[str] | None = None,
    families: Sequence[tuple[str, str]] | None = None,
    stance_tables: Sequence[str] = (),
    precision_per_label: int = 20,
    log: Callable = print,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vocabulary + answers → tables. Nothing else goes in: no plan, no sweep, no LLM.

    ``texts`` and ``groups`` are ``{prompt name: {doc id: text}}`` and ``{prompt name: {doc id:
    group}}``; with several prompts the ids become ``"<name>:<id>"`` and the shares are also
    given by prompt. Groups are ordered by ``group_order``, else by ``families`` (see
    :func:`order_groups`). Writes ``kw_tables.csv``, ``audit.csv`` and ``precision_sample.csv`` in
    ``out``; returns (tables, audit)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    multi = len(texts) > 1
    all_texts, prompt_of = bundle(texts)
    all_groups = {(f"{n}:{d}" if multi else d): g for n, gs in groups.items() for d, g in gs.items()}
    order = list(group_order) if group_order else order_groups(
        sorted({all_groups[d] for d in all_texts if all_groups.get(d)}), families=list(families or []))
    log(f"   tables count all {len(all_texts)} answers")
    X = match_matrix(all_texts, vocab)
    sh = shares(X, all_groups, group_order=order)
    if multi:
        sh = pd.concat([sh.assign(by="model"), shares(X, prompt_of, group_order=list(texts)).assign(by="prompt")])
    sh.to_csv(out / "kw_tables.csv", index=False)
    audit = pd.concat([check_examples(vocab), lint_vocabulary(all_texts, vocab, matrix=X, stance_tables=stance_tables)],
                      ignore_index=True)
    audit.to_csv(out / "audit.csv", index=False)
    counts = audit["kind"].value_counts()
    precision_sample(all_texts, vocab, per_label=precision_per_label, groups=all_groups).to_csv(
        out / "precision_sample.csv", index=False)
    log(f"   audit: {len(audit)} warnings ({', '.join(f'{k} {v}' for k, v in counts.items()) or 'none'}) → {out / 'audit.csv'}")
    return sh, audit


def run_plan(
    prompts: Sequence[PromptData],
    out: str | Path,
    *,
    question: str = "",
    families: Sequence[tuple[str, str]] | None = None,
    plan_model: str,
    extra_body: dict | None = None,
    min_docs: int = 5,
    alias_labels: Mapping[str, str] | None = None,
    replan: bool = False,
    resame: bool = False,
    plan_only: bool = False,
    stop_after: str | None = None,
    offline: bool = False,
    concepts=None,
    precision_per_label: int = 20,
    log: Callable = print,
) -> PlanRun:
    """Plan → vocabulary → tables for one prompt or a bundle (several share one plan; ids become
    ``"<name>:<id>"``). ``families`` orders the groups (see :func:`order_groups`). The plan is
    proposed by ``plan_model`` only if ``out/plan.yaml`` is missing or ``replan``; the 'same'
    groups only if the plan has none yet or ``resame``. Both cost money; everything else is free.
    ``concepts`` (a path or dict, see :func:`~flashtopic.vocab.plan.load_concepts`) gives labels
    named after a shared concept that concept's pattern.

    Stopping early and spending nothing:

    * ``stop_after="plan"`` makes every paid decision and stops: the plan and its 'same' groups
      are proposed (if missing) and saved to ``plan.yaml``, then the run returns before the
      vocabulary. Edit or approve ``plan.yaml`` there; the build that follows is free.
    * ``offline=True`` never calls an LLM: if the plan or its 'same' groups would have to be
      proposed, it raises :class:`OfflineError` instead (before writing anything but the
      variation tables). ``replan`` / ``resame`` with ``offline`` raise too.
    * ``plan_only`` (older) stops after the plan, before the 'same' groups are proposed.

    ``log`` receives every progress line (``print`` by default; pass a stderr writer to keep
    stdout for results)."""
    if stop_after not in (None, "plan"):
        raise ValueError(f"stop_after must be None or 'plan', not {stop_after!r}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = [p.name for p in prompts]
    multi = len(prompts) > 1
    key = (lambda n, d: f"{n}:{d}") if multi else (lambda n, d: d)
    run = PlanRun(plan=None)

    # 1. swept sample, mentions, merged names, tags
    swept = {p.name: [d for d in p.texts if d in p.entities] for p in prompts}  # answer order
    texts, prompt_of = bundle({p.name: {d: p.texts[d] for d in swept[p.name]} for p in prompts})
    groups = {key(p.name, d): p.groups[d] for p in prompts for d in swept[p.name]}
    raw = {key(p.name, d): p.entities[d] for p in prompts for d in swept[p.name]}
    models = order_groups(sorted(set(groups.values())), families=list(families or []))
    mentions = compile_mentions(raw, texts, groups)
    merged = merge_spellings(compile_vocab(mentions, models), alias_labels=alias_labels)
    tags = (pd.concat([p.tags for p in prompts]).assign(_k=lambda d: d["ngram"].str.lower())
            .drop_duplicates("_k").drop(columns="_k"))
    log(f"1. {len(texts)} answers ({', '.join(names)}), {len(models)} models; {len(mentions)} sweep mentions, "
        f"{merged['name'].nunique()} merged names; {len(tags)} tagged n-grams")

    # 2. variation
    nv = name_variation(merged, mentions, groups, prompts=prompt_of if multi else None, min_docs=min_docs)
    pv = phrase_variation(texts, tags, groups, prompts=prompt_of if multi else None, min_docs=min_docs)
    nv.to_csv(out / "names_variation.csv", index=False)
    pv.to_csv(out / "phrases_variation.csv", index=False)
    log(f"2. variation: {len(nv)} names, {len(pv)} phrases; most uneven across models:")
    for r in nv[nv["share"] >= 0.1].nlargest(6, "spread").itertuples():
        log(f"     {r.category}: {r.name} V={r.spread} ({r.share:.0%}; {r.top_group} {r.top_rate:.0%}, "
            f"{r.low_group} {r.low_rate:.0%})")

    # 3. plan
    plan_path = out / "plan.yaml"
    prompt_texts = [p.prompt for p in prompts]
    if plan_path.exists() and not replan:
        plan = load_plan(plan_path)
        log(f"3. plan: using {plan_path} as it is")
    else:
        if offline:
            raise OfflineError(f"no plan to use offline: {plan_path} is missing" if not plan_path.exists()
                               else "replan=True needs an LLM call; run without offline")
        try:
            plan, cost = run_propose_plan(prompt_texts, nv, pv, question=question,
                                          examples=example_answers(texts, groups, k=4),
                                          model=plan_model, cache_path=out / "plan_calls.jsonl", extra_body=extra_body)
        except PlanError as e:
            log(f"3. plan failed (${e.cost:.3f}): {e}")
            run.cost += e.cost
            run.error = str(e)
            return run
        run.cost += cost
        save_plan(plan, plan_path)
        log(f"3. plan proposed by {plan_model} (${cost:.3f}) → {plan_path}")
    run.plan = plan
    log(plan.summary())
    if plan.notes:
        log(f"   notes: {plan.notes}")
    if plan_only:
        return run

    # 4. vocabulary
    vocab, sources = vocab_from_plan(plan, merged, mentions=mentions, min_docs=min_docs)
    vocab, sources, auto = merge_same(vocab, [], sources)  # spelling, accent and plural variants
    if plan.same is None or resame:
        if offline:
            raise OfflineError(f"{plan_path} has no 'same' groups yet; propose them first "
                               "(run_plan with stop_after='plan')" if plan.same is None
                               else "resame=True needs an LLM call; run without offline")
        try:
            plan.same, scost = run_propose_same(vocab, prompt_texts, model=plan_model,
                                                skip=[x.name for x in plan.axes if x.kind == "figures"],
                                                cache_path=out / "same_calls.jsonl", extra_body=extra_body)
            run.cost += scost
            save_plan(plan, plan_path)
            log(f"   same thing, different words: {len(plan.same)} groups proposed by {plan_model} "
                f"(${scost:.3f}) → 'same' in {plan_path}")
        except PlanError as e:
            run.cost += e.cost
            run.error = str(e)
            log(f"   same-label proposal failed (${e.cost:.3f}): {e}; merging spelling variants only")
    if stop_after == "plan":
        log(f"   stopped after the plan: review {plan_path}, then build")
        return run
    vocab, sources, listed = merge_same(vocab, plan.same or [], sources)
    run.merged = auto + listed
    if concepts is not None:
        vocab, used = apply_concepts(vocab, concepts, skip_tables=[x.name for x in plan.axes if x.kind == "figures"])
        log(f"   shared concepts: {len(used)} labels use a concept's pattern"
            + (f" ({', '.join(sorted({c for _, c in used}))})" if used else ""))
    before = sweep_agreement(texts, vocab, sources, mentions, merged)
    vocab, tlog = tighten(texts, vocab, sources, mentions, merged)
    vocab, unmatched = drop_unmatched(texts=texts, vocab=vocab, tables=[x.name for x in plan.axes if x.kind == "figures"])
    after = sweep_agreement(texts, vocab, sources, mentions, merged)
    tlog.to_csv(out / "tighten_log.csv", index=False)
    after.to_csv(out / "label_checks.csv", index=False)
    save_vocabulary(vocab, out / "vocab.yaml", header=f"Built from {plan_path.name} by flashtopic.vocab.vocab_from_plan, "
                                                     "then tightened against the sweep.")
    run.vocab = vocab
    log(f"4. vocabulary: {len(vocab.labels())} labels in {len(vocab.tables)} tables → {out / 'vocab.yaml'}")
    for k, ms in run.merged:
        log(f"     merged into {k}: {'; '.join(ms)}")
    for t in vocab.tables.values():
        log(f"     {t.name}: {len(t.labels)}")
    dropped = (tlog["action"] == "dropped").sum() if len(tlog) else 0
    log(f"   tighten: {dropped} ambiguous alternatives dropped, "
        f"{(tlog['action'] == 'needs_context').sum() if len(tlog) else 0} need context")
    for r in tlog.head(8).itertuples():
        log(f"     {r.action}: {r.label} {r.alternative!r} ({r.extra} of {r.alt_hits} docs outside the sweep's; "
            f"recall {r.recall_before} → {r.recall_after})")
    if unmatched:
        log(f"   figures matching no answer, dropped: {', '.join(unmatched)}")
    for name, df in (("before", before), ("after", after)):
        if len(df):
            log(f"   sweep agreement {name}: median recall {df['recall'].median():.3f}, median precision "
                f"{df['precision'].median():.3f}, precision < 0.5: {(df['precision'] < 0.5).sum()} labels")

    # 5. tables: every answer, not only the swept sample
    stance = [x.name for x in plan.axes if x.kind == "claims"]
    run.tables, run.audit = count_vocabulary(
        {p.name: p.texts for p in prompts}, {p.name: p.groups for p in prompts}, vocab, out, group_order=models,
        stance_tables=stance, precision_per_label=precision_per_label, log=log)
    judge = [{"name": j.name, "kind": j.kind, "varies": j.varies, "evidence": j.evidence} for j in plan.judge_axes()]
    if judge:
        import yaml

        (out / "judge_axes.yaml").write_text(yaml.safe_dump(judge, allow_unicode=True, sort_keys=False), encoding="utf-8")
    log(f"5. tables → {out / 'kw_tables.csv'}; {len(judge)} axes need a codebook and judge"
        + (f" → {out / 'judge_axes.yaml'}" if judge else ""))
    return run
