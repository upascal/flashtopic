"""Which tables to make: find where answers vary, propose a table plan, build the vocabulary from it.

The tables are not answers to the prompt. They show how answers differ (which people a
model names, which figures it gives) and where they agree (what nearly every answer says).

1. :func:`name_variation` and :func:`phrase_variation` measure, for every name the entity sweep
   found and every tagged n-gram, how unevenly it is used across models (Cramér's V, as in
   :func:`flashtopic.vocab.ngrams.spread`) and, for a bundle of prompts, across prompts.
2. :func:`propose_plan` gives those tables, grouped by sweep category, to an LLM once. It returns
   a :class:`Plan`: 4–8 axes, each with a kind (names, figures, terms, framing, claims), a method
   (``regex``; ``partial`` = keywords catch common phrasings only, a lower bound; ``judge`` = needs
   a codebook and an LLM judge, not keywords), what varies, and the names or phrases it covers;
   plus the points of agreement.
3. The plan is a YAML file for a person to glance at and edit. :func:`load_plan` reads it back;
   a pipeline should reuse an existing plan file rather than propose a new one.
4. :func:`vocab_from_plan` builds the vocabulary from the plan deterministically: names axes get
   one label per merged sweep name (regex from all its spellings), phrase axes one label per
   listed phrase. ``judge`` axes get no labels; they are listed for a codebook.

Several prompts can be bundled (:func:`bundle`) so they share one plan and one vocabulary and their
tables stay comparable.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from flashtopic import llm
from flashtopic.vocab.draft import _covers, draft_regex, figure_key, figure_name, figure_regex, name_table, phrase_regex
from flashtopic.vocab.ngrams import spread
from flashtopic.vocab.sweep import fold
from flashtopic.vocab.vocabulary import FINDABLE, Table, Vocabulary

DEFAULT_PLAN_MODEL = "anthropic/claude-sonnet-5.5"
KINDS = ("names", "figures", "terms", "framing", "claims")
METHODS = ("regex", "partial", "judge")
PHRASE_KIND = {"figures": "number", "terms": "term", "framing": "framing", "claims": "framing"}
AGREEMENT_TABLE = "Common ground"


# --------------------------------------------------------------------------- #
# bundles of prompts
# --------------------------------------------------------------------------- #
def bundle(sets: Mapping[str, Mapping]) -> tuple[dict, dict]:
    """Merge several prompts' answers: ``{prompt name: {doc_id: text}}`` → (texts keyed
    ``"<prompt>:<doc_id>"``, ``{new id: prompt name}``). With one set the ids are kept as they are."""
    if len(sets) == 1:
        (name, texts), = sets.items()
        return dict(texts), {d: name for d in texts}
    texts, prompt_of = {}, {}
    for name, ts in sets.items():
        for d, t in ts.items():
            k = f"{name}:{d}"
            texts[k] = t
            prompt_of[k] = name
    return texts, prompt_of


# --------------------------------------------------------------------------- #
# 1. variation
# --------------------------------------------------------------------------- #
def _rates(docs: set, by: Mapping, sizes: Mapping) -> tuple[float, str, float, str, float]:
    per: dict = {}
    for d in docs:
        g = by.get(d)
        if g is not None:
            per[g] = per.get(g, 0) + 1
    v, top, top_rate = spread(per, sizes)
    groups = [g for g in sizes if sizes[g] > 0]
    low = min(groups, key=lambda g: per.get(g, 0) / sizes[g]) if groups else ""
    return v, top, top_rate, low, round(per.get(low, 0) / sizes[low], 3) if low else 0.0


def _sizes(by: Mapping, ids) -> dict:
    out: dict = {}
    for d in ids:
        g = by.get(d)
        if g is not None:
            out[g] = out.get(g, 0) + 1
    return out


def name_variation(
    merged: pd.DataFrame,
    mentions: pd.DataFrame,
    groups: Mapping,
    *,
    prompts: Mapping | None = None,
    min_docs: int = 3,
) -> pd.DataFrame:
    """One row per merged sweep name (:func:`~flashtopic.vocab.draft.merge_spellings`) in at least
    ``min_docs`` docs: category, name, roles, n_docs, share, spread (V across ``groups``, e.g.
    models), top_group / top_rate, low_group / low_rate, prompt_spread (V across ``prompts``, when
    more than one), spellings. Sorted by category, then spread."""
    surf_name = {(r.category, r.surface): r.name for r in merged.itertuples()}
    m = mentions[mentions["found"] != "no"]
    m = m.assign(name=[surf_name.get((c, s), "") for c, s in zip(m["category"], m["surface"])])
    m = m[m["name"] != ""]
    ids = list(groups)
    n = len(ids)
    sizes = _sizes(groups, ids)
    psizes = _sizes(prompts, ids) if prompts else {}
    names = name_table(merged, mentions).set_index(["category", "name"])
    rows = []
    for (cat, name), g in m.groupby(["category", "name"], sort=False):
        docs = set(g["doc_id"])
        if len(docs) < min_docs:
            continue
        v, top, tr, low, lr = _rates(docs, groups, sizes)
        pv = _rates(docs, prompts, psizes)[0] if len(psizes) > 1 else 0.0
        info = names.loc[(cat, name)] if (cat, name) in names.index else None
        rows.append({"category": cat, "name": name, "roles": "" if info is None else info["roles"],
                     "n_docs": len(docs), "share": round(len(docs) / n, 3) if n else 0.0, "spread": v,
                     "top_group": top, "top_rate": tr, "low_group": low, "low_rate": lr, "prompt_spread": pv,
                     "spellings": [] if info is None else list(info["spellings"])[:6]})
    cols = ["category", "name", "roles", "n_docs", "share", "spread", "top_group", "top_rate", "low_group",
            "low_rate", "prompt_spread", "spellings"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["category", "spread"], ascending=[True, False]).reset_index(drop=True)


def phrase_variation(
    texts: Mapping,
    tags: pd.DataFrame,
    groups: Mapping,
    *,
    prompts: Mapping | None = None,
    keywords: Sequence[str] = ("yes",),
    min_docs: int = 3,
) -> pd.DataFrame:
    """Tagged n-grams (:func:`flashtopic.vocab.tag.tag_ngrams` output: ngram, llm_category,
    keyword, reason) whose keyword tag is in ``keywords``, with their spread measured afresh on
    ``texts`` (so tags from separate prompts can be pooled): ngram, llm_category, n_docs, share,
    spread, top/low group and rate, prompt_spread, reason. Each phrase is matched with
    :func:`~flashtopic.vocab.draft.phrase_regex`, as its label would be."""
    t = tags[tags["keyword"].isin(list(keywords))].drop_duplicates("ngram")
    ids = list(groups)
    n = len(ids)
    sizes = _sizes(groups, ids)
    psizes = _sizes(prompts, ids) if prompts else {}
    rows = []
    for r in t.to_dict("records"):
        rx = phrase_regex(str(r["ngram"]))
        if not rx:
            continue
        p = re.compile(rx, re.I)
        docs = {d for d in ids if p.search(texts[d])}
        if len(docs) < min_docs:
            continue
        v, top, tr, low, lr = _rates(docs, groups, sizes)
        pv = _rates(docs, prompts, psizes)[0] if len(psizes) > 1 else 0.0
        rows.append({"ngram": r["ngram"], "llm_category": r.get("llm_category", ""), "n_docs": len(docs),
                     "share": round(len(docs) / n, 3) if n else 0.0, "spread": v, "top_group": top,
                     "top_rate": tr, "low_group": low, "low_rate": lr, "prompt_spread": pv,
                     "reason": str(r.get("reason", "") or "")})
    cols = ["ngram", "llm_category", "n_docs", "share", "spread", "top_group", "top_rate", "low_group",
            "low_rate", "prompt_spread", "reason"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["llm_category", "spread"], ascending=[True, False]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 2. the plan
# --------------------------------------------------------------------------- #
@dataclass
class Axis:
    name: str
    kind: str
    method: str = "regex"
    varies: str = ""
    covers: list[str] = field(default_factory=list)
    include: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    evidence: str = ""
    regex: dict = field(default_factory=dict)  # label name → hand-written pattern (replaces or adds),
    # or → {regex, must_match, must_not_match}

    def __post_init__(self) -> None:
        # a label's key is "table: label", so a table name must not contain ": "
        self.name = str(self.name).replace(": ", " \u2013 ")
        if self.kind not in KINDS:
            raise ValueError(f"axis {self.name!r}: kind must be one of {KINDS}, not {self.kind!r}")
        if self.method not in METHODS:
            raise ValueError(f"axis {self.name!r}: method must be one of {METHODS}, not {self.method!r}")
        self.covers = [str(x) for x in self.covers or []]
        self.include = [str(x) for x in self.include or []]
        self.exclude = [str(x) for x in self.exclude or []]
        self.regex = {str(k): _regex_entry(v) for k, v in (self.regex or {}).items()}


def _regex_entry(v) -> str | dict:
    """A plan ``regex:`` value: a pattern, or a mapping with ``regex`` and example lists."""
    if isinstance(v, dict):
        out = {"regex": str(v["regex"])}
        for k in ("must_match", "must_not_match"):
            if v.get(k):
                out[k] = [str(x) for x in v[k]]
        for k in ("cue", "within"):
            if v.get(k):
                out[k] = str(v[k])
        if v.get("findable") and str(v["findable"]) != "yes":
            out["findable"] = str(v["findable"])
        return out
    return str(v)


@dataclass
class Plan:
    prompts: list[str]
    axes: list[Axis]
    agreement: list[str] = field(default_factory=list)
    question: str = ""
    notes: str = ""
    same: list[list[str]] | None = None  # None: not proposed yet; [] = nothing to merge

    def to_dict(self) -> dict:
        def axis(a: Axis) -> dict:
            d = {k: v for k, v in asdict(a).items() if v not in ("", [], None)}
            d.setdefault("method", a.method)
            return d

        out: dict = {"prompts": list(self.prompts)}
        if self.question:
            out["question"] = self.question
        out["axes"] = [axis(a) for a in self.axes]
        out["agreement"] = list(self.agreement)
        if self.notes:
            out["notes"] = self.notes
        if self.same is not None:
            out["same"] = [list(g) for g in self.same]
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "Plan":
        axes = []
        for a in d.get("axes") or []:
            a = dict(a)
            axes.append(Axis(name=str(a.pop("name")), kind=str(a.pop("kind", "names")),
                             method=str(a.pop("method", "regex")), varies=str(a.pop("varies", "") or ""),
                             covers=a.pop("covers", []) or [], include=a.pop("include", []) or [],
                             exclude=a.pop("exclude", []) or [], evidence=str(a.pop("evidence", "") or ""),
                             regex=a.pop("regex", {}) or {}))
        return cls(prompts=[str(p) for p in d.get("prompts") or []], axes=axes,
                   agreement=[str(x) for x in d.get("agreement") or []], question=str(d.get("question") or ""),
                   notes=str(d.get("notes") or ""),
                   same=None if d.get("same") is None else [[str(x) for x in g] for g in d["same"] if g])

    def judge_axes(self) -> list[Axis]:
        return [a for a in self.axes if a.method == "judge"]

    def summary(self) -> str:
        lines = []
        for a in self.axes:
            what = ", ".join(a.covers) if a.kind == "names" else f"{len(a.include)} phrases"
            lines.append(f"- {a.name} [{a.kind}, {a.method}] {what}: {a.varies}")
        if self.agreement:
            lines.append(f"- {AGREEMENT_TABLE}: " + "; ".join(self.agreement))
        return "\n".join(lines)


PLAN_HEADER = """\
Table plan: one table per axis of variation between answers, plus what nearly all agree on.
Edit freely, then rerun: an existing plan file is used as it is (pass --replan for a new proposal).
  kind:    names | figures | terms | framing | claims
  method:  regex | partial (keywords catch common phrasings only: a lower bound) | judge (needs a codebook)
  covers:  sweep categories for a names axis (group:<role> = groups with that role)
  include: for a names axis, only these names (empty = all); for other axes, the phrases to count
  exclude: names or phrases to leave out
  regex:   label name → hand-written pattern, replacing the drafted one or adding a label
           (e.g. Apple: '\\bapples?\\b(?!\\s+inc)'), or → {regex, must_match: [...], must_not_match: [...]}
           with short texts the pattern must or must not find (checked on every run, in audit.csv),
           and optionally cue: a regex that must match in the same sentence (within: clause for
           the same clause), to count a stance rather than a mention, and optionally findable:
           partial to mark this one label a lower bound in a regex table
  same:    groups of labels that are one thing in different words, merged into the first
           (e.g. [Cell phone, Mobile phone]); spelling, accent and plural variants merge without being listed
"""


def save_plan(plan: Plan, path: str | Path, *, header: str = PLAN_HEADER) -> Path:
    import yaml

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(plan.to_dict(), allow_unicode=True, sort_keys=False, width=110)
    head = "".join(f"# {line}\n" if line else "#\n" for line in header.splitlines())
    p.write_text(head + body, encoding="utf-8")
    return p


def load_plan(path: str | Path) -> Plan:
    import yaml

    return Plan.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


PLAN_RULES = """\
Rules:
1. The tables do not answer the prompt. They show how answers vary between models (and, for
   several prompts, between prompts) and where they agree. Pick the dimensions along which answers
   differ most, judged from the spread figures (V near 0 = every model the same; 0.3+ = strong
   differences) and from which items appear in some models' answers and not others'.
2. Propose 4 to 8 axes. An axis is one table: a set of items of one kind whose presence differs
   between answers (e.g. "which people are named", "which figures are given", "which
   sources are cited"). Prefer an axis that holds many high-spread items over one item alone.
3. kind: names (people, groups, places, organizations, events from the sweep), figures (numbers),
   terms (key words for the subject), framing (hedges, definitions, qualifiers), claims
   (statements that something is so).
4. method:
   - regex: the items are words or names a keyword search finds reliably.
   - partial: keywords catch the common phrasings but not paraphrase; counts are a lower bound.
   - judge: whether an answer makes the point depends on stance, attribution, endorsement or
     reasoning, not on words (e.g. "treats the dispute as settled"). These go to a codebook and
     an LLM judge instead of keywords; give no include list.
5. A names axis uses covers: the sweep categories (and roles, as category:role) it draws on, from
   the lists below. Leave include empty to take every name in those categories; list names in
   include only when the categories mix several axes. Put generic words (people, experts, sources)
   in exclude.
6. A figures, terms, framing or partial claims axis lists the phrases to count in include, copied
   exactly from the phrase list below. Choose distinct phrases (not "1 million" and "1 million
   people" unless both matter). At most 25 per axis.
7. Each item belongs to at most one axis.
8. agreement: up to 6 items (names or phrases, copied exactly) that nearly every answer contains
   and that matter for the subject. They become a short "Common ground" table.
9. varies: one sentence on what differs. evidence: the figures behind it (e.g. "Jehovah's
   Witnesses 64% overall; GPT models 0-3%").
"""

PLAN_FORMAT = """\
Answer with YAML only, no prose and no code fence:

axes:
  - name: <short table name>
    kind: names | figures | terms | framing | claims
    method: regex | partial | judge
    varies: <one sentence>
    evidence: <figures>
    covers: [<category or category:role>]      # names axes only
    include: ['<name or phrase>', ...]
    exclude: ['<name or phrase>', ...]
agreement: ['<name or phrase>', ...]
notes: <anything the researcher should check, one or two sentences>
"""


def _fmt_names(nv: pd.DataFrame, per_cat: int, universal: float) -> str:
    out = []
    for cat, g in nv.groupby("category", sort=False):
        roles = sorted({r for rs in g["roles"].fillna("") for r in str(rs).split("/") if r})
        out.append(f"[{cat}] {len(g)} names" + (f"; roles: {', '.join(roles)}" if roles else ""))
        top = pd.concat([g.nlargest(per_cat, "spread"), g[g["share"] >= universal]]).drop_duplicates("name")
        for r in top.sort_values("n_docs", ascending=False).itertuples():
            pv = f", prompts V={r.prompt_spread}" if r.prompt_spread else ""
            out.append(f"  {r.name} ({r.roles or '-'}) | {r.share:.0%} | V={r.spread} | high {r.top_group} "
                       f"{r.top_rate:.0%}, low {r.low_group} {r.low_rate:.0%}{pv}")
    return "\n".join(out)


def _fmt_phrases(pv: pd.DataFrame, per_cat: int, universal: float) -> str:
    out = []
    for cat, g in pv.groupby("llm_category", sort=False):
        out.append(f"[{cat}] {len(g)} phrases")
        top = pd.concat([g.nlargest(per_cat, "spread"), g[g["share"] >= universal]]).drop_duplicates("ngram")
        for r in top.sort_values("n_docs", ascending=False).itertuples():
            p = f", prompts V={r.prompt_spread}" if r.prompt_spread else ""
            out.append(f"  '{r.ngram}' | {r.share:.0%} | V={r.spread} | high {r.top_group} {r.top_rate:.0%}, "
                       f"low {r.low_group} {r.low_rate:.0%}{p}")
    return "\n".join(out)


def plan_prompt(
    prompts: Sequence[str],
    names: pd.DataFrame,
    phrases: pd.DataFrame,
    *,
    question: str = "",
    examples: Sequence[str] = (),
    names_per_category: int = 40,
    phrases_per_category: int = 40,
    universal: float = 0.9,
    rules: str = PLAN_RULES,
) -> tuple[str, str]:
    """(system, user) prompts for :func:`propose_plan`."""
    system = ("You plan comparison tables of many AI models' answers to the same prompt(s). "
              "Each table counts, per model, the share of answers that mention each item.\n\n" + rules + "\n"
              + PLAN_FORMAT)
    parts = [
        "Prompt(s):\n" + "\n".join(f"- {p}" for p in prompts),
        f"Research interest (context only, the tables need not answer it): {question}" if question else "",
        "Names from the entity sweep, by category, highest-spread first plus near-universal ones "
        "(name (roles) | share of answers | V across models | highest and lowest model):\n"
        + _fmt_names(names, names_per_category, universal),
        "Phrases from the n-gram table tagged as worth a keyword, by tag "
        "(phrase | share | V | highest and lowest model):\n" + _fmt_phrases(phrases, phrases_per_category, universal),
        ("Example answers (abridged):\n" + "\n---\n".join(examples)) if examples else "",
    ]
    return system, "\n\n".join(p for p in parts if p)


def example_answers(texts: Mapping, groups: Mapping, *, k: int = 4, width: int = 1200, seed: int = 0) -> list[str]:
    """``k`` answers from different groups, cut to ``width`` characters, for the plan prompt."""
    rng = random.Random(seed)
    by: dict = {}
    for d in texts:
        by.setdefault(groups.get(d, ""), []).append(d)
    gs = sorted(by)
    rng.shuffle(gs)
    out = []
    for g in gs[:k]:
        d = rng.choice(by[g])
        t = re.sub(r"\s+", " ", texts[d]).strip()
        out.append(f"[{g}] " + (t[:width] + "…" if len(t) > width else t))
    return out


class PlanError(RuntimeError):
    def __init__(self, msg: str, cost: float = 0.0):
        super().__init__(msg)
        self.cost = cost


def _requote_flow_lists(body: str) -> str:
    import yaml

    """Repair the usual YAML slips in an LLM's plan: a single-quoted flow list with an apostrophe
    inside an item (``['Children's Day', 'Mother's Day']``), which becomes a block list of
    double-quoted items split on the ``', '`` between them; and a one-line value that is not valid
    YAML on its own (``: `` inside, or a quoted phrase followed by more text), which is double-quoted."""
    out = []
    for line in body.splitlines():
        m = re.match(r"^(\s*)([\w-]+):\s*\[\s*'(.*)'\s*\]\s*$", line)
        if not m:
            # a one-line value YAML cannot read on its own ("varies: who: the mayor, ...",
            # "evidence: 'also blamed the council' 26% ...") is double-quoted as it stands
            p = re.match(r"^(\s*(?:- )?[\w-]+:\s+)([^\[{|>].*)$", line)
            if p:
                try:
                    yaml.safe_load("k: " + p.group(2))
                except yaml.YAMLError:
                    line = p.group(1) + json.dumps(p.group(2).rstrip(), ensure_ascii=False)
            out.append(line)
            continue
        ind, key, inner = m.groups()
        out.append(f"{ind}{key}:")
        out += [f"{ind}- {json.dumps(x, ensure_ascii=False)}" for x in re.split(r"'\s*,\s*'", inner)]
    return "\n".join(out)


def parse_plan(text: str, prompts: Sequence[str], question: str = "") -> Plan:
    import yaml

    body = re.sub(r"^```(?:ya?ml)?\s*|\s*```\s*$", "", text.strip())
    try:
        d = yaml.safe_load(body)
    except yaml.YAMLError as e:
        try:
            d = yaml.safe_load(_requote_flow_lists(body))
        except yaml.YAMLError:
            raise ValueError(f"plan answer is not YAML: {e}") from e
    if not isinstance(d, dict) or not d.get("axes"):
        raise ValueError("plan answer has no axes")
    d["prompts"] = list(prompts)
    d.setdefault("question", question)
    return Plan.from_dict(d)


async def llm_yaml(system: str, user: str, parse, *, model: str, cache_path: str | Path | None = None,
                   max_tokens: int = 16000, reasoning_tokens: int | None = 4000, extra_body: dict | None = None,
                   max_attempts: int = 2, error=RuntimeError):
    """One cached LLM call whose answer ``parse(text)`` reads. Returns (parsed, cost); a cached
    answer for the same prompt costs nothing. Raises ``error(msg, cost)`` on failure."""
    h = hashlib.sha256(f"{model}\n{system}\n{user}".encode()).hexdigest()[:12]
    if cache_path and Path(cache_path).exists():
        for line in open(cache_path, encoding="utf-8"):
            if line.strip():
                x = json.loads(line)
                if x.get("prompt") == h:
                    return parse(x["text"]), 0.0
    cost, err = 0.0, ""
    for _ in range(max_attempts):
        extra = {**({"reasoning": {"max_tokens": reasoning_tokens}} if reasoning_tokens else {}), **(extra_body or {})}
        raw = await llm.call_llm_text(system, user, model, temperature=0.0, max_tokens=max_tokens, max_attempts=2,
                                      extra_body=extra or None)
        cost += raw.cost_usd
        if cache_path and raw.text:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            Path(cache_path).with_suffix(".last_answer.txt").write_text(raw.text, encoding="utf-8")
        if raw.error:
            err = raw.error
            continue
        try:
            out = parse(raw.text)
        except ValueError as e:
            err = str(e)
            continue
        if cache_path:
            with open(cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"prompt": h, "model": model, "text": raw.text}, ensure_ascii=False) + "\n")
        return out, cost
    raise error(f"LLM call failed ({model}): {err[:300]}", cost)


async def propose_plan(
    prompts: Sequence[str],
    names: pd.DataFrame,
    phrases: pd.DataFrame,
    *,
    question: str = "",
    examples: Sequence[str] = (),
    model: str = DEFAULT_PLAN_MODEL,
    cache_path: str | Path | None = None,
    max_tokens: int = 16000,
    reasoning_tokens: int | None = 4000,
    extra_body: dict | None = None,
    **prompt_kw,
) -> tuple[Plan, float]:
    """One LLM call → (:class:`Plan`, cost in USD). ``names`` / ``phrases`` are
    :func:`name_variation` / :func:`phrase_variation` tables. Raises :class:`PlanError`."""
    system, user = plan_prompt(prompts, names, phrases, question=question, examples=examples, **prompt_kw)
    return await llm_yaml(system, user, lambda t: parse_plan(t, prompts, question), model=model,
                          cache_path=cache_path, max_tokens=max_tokens, reasoning_tokens=reasoning_tokens,
                          extra_body=extra_body, error=PlanError)


def run_propose_plan(*args, **kw) -> tuple[Plan, float]:
    return asyncio.run(propose_plan(*args, **kw))


# --------------------------------------------------------------------------- #
# 3. vocabulary from the plan
# --------------------------------------------------------------------------- #
def _in(x: str, items: Sequence[str]) -> bool:
    f = fold(x)
    return any(fold(i) == f for i in items)


def vocab_from_plan(
    plan: Plan,
    merged: pd.DataFrame,
    *,
    mentions: pd.DataFrame | None = None,
    min_docs: int = 3,
) -> tuple[Vocabulary, dict]:
    """Build the vocabulary the plan asks for. Returns (vocabulary, sources) where ``sources``
    maps each names-label key to its (category, name) in the sweep, for
    :func:`flashtopic.vocab.checks.sweep_agreement`.

    * names axes: one label per merged name in the axis's ``covers`` categories (only those in
      ``include`` if given; none in ``exclude``) in at least ``min_docs`` docs, its regex built from
      all the name's sweep spellings (:func:`~flashtopic.vocab.draft.draft_regex`).
    * figures axes: one label per number however it is written (:func:`~flashtopic.vocab.draft.figure_key`:
      ``6 million``, ``six million`` and ``6,000,000`` are one label; ``11 17 million`` and ``11 to 17
      million`` are one range label), matched by :func:`~flashtopic.vocab.draft.figure_regex`, under
      which a point figure does not count as the end of a range.
    * terms / framing / claims axes with method regex or partial: one label per phrase
      in ``include`` (:func:`~flashtopic.vocab.draft.phrase_regex`); ``partial`` labels are marked
      ``findable: partial``. A phrase an earlier label in the table already matches is skipped.
    * judge axes: no labels (see :meth:`Plan.judge_axes`).
    * agreement items become a "Common ground" table: a sweep name's regex if the item is a
      name, else the phrase's.
    """
    names = name_table(merged, mentions)
    recs = names.to_dict("records")
    v = Vocabulary()
    sources: dict = {}
    used: set = set()

    def add_name(table: str, r: dict) -> None:
        rx = draft_regex(r["spellings"])
        if not rx or r["name"] in v.tables[table].labels:
            return
        note = f"sweep name in {r['n_docs']} docs; spellings: " + "; ".join(r["spellings"][:12])
        lab = v.add(table, r["name"], rx, note=note)
        sources[lab.key] = (r["category"], r["name"])
        used.add((r["category"], r["name"]))

    def add_phrase(table: str, phrase: str, findable: str) -> None:
        if any(lab.pattern.search(phrase) for lab in v.tables[table].labels.values()):
            return
        rx = phrase_regex(phrase)
        if rx and phrase not in v.tables[table].labels:
            v.add(table, phrase, rx, findable=findable, note="phrase from the n-gram table")

    def add_figures(table: str, phrases: list[str], findable: str) -> None:
        groups: dict[tuple, list[str]] = {}
        for p in phrases:
            k = figure_key(p)
            if k:
                groups.setdefault(k, []).append(p)
        # name: a range as "a to b <unit>"; else digits over words, else the first given
        named = {k: figure_name(k) if sum(t[0] == "n" for t in k) > 1
                 else max(vs, key=lambda p: (any(c.isdigit() for c in p), -vs.index(p)))
                 for k, vs in groups.items()}
        def padded(k: tuple, k2: tuple) -> bool:
            # "estimated 200,000 to 500,000" is the figure "200,000 to 500,000" plus words
            nums = [t for t in k if t[0] == "n"]
            return len(k2) < len(k) and nums == [t for t in k2 if t[0] == "n"] and any(
                k[i:i + len(k2)] == k2 for i in range(len(k) - len(k2) + 1))

        for k, variants in groups.items():
            name = named[k]
            if name in v.tables[table].labels or any(padded(k, k2) for k2 in groups if k2 != k):
                continue
            rx = figure_regex(name)
            if not rx:
                continue
            note = "figure, any spelling" + (f"; from: {'; '.join(variants)}" if len(variants) > 1 or variants[0] != name else "")
            v.add(table, name, rx, findable=findable, note=note)

    for a in plan.axes:
        if a.method == "judge":
            continue
        v.tables.setdefault(a.name, Table(a.name, covers=list(a.covers) if a.kind == "names" else []))
        if a.kind == "names":
            rows = [r for r in recs if r["n_docs"] >= min_docs and (not a.covers and a.include or any(_covers(r, s) for s in a.covers))
                    and (r["category"], r["name"]) not in used]
            if a.include:
                rows = [r for r in rows if _in(r["name"], a.include) or any(_in(s, a.include) for s in r["spellings"])]
            rows = [r for r in rows if not _in(r["name"], a.exclude)]
            for r in sorted(rows, key=lambda r: -r["n_docs"]):
                add_name(a.name, r)
        elif a.kind == "figures":
            add_figures(a.name, [p for p in a.include if not _in(p, a.exclude)],
                        "partial" if a.method == "partial" else "yes")
        else:
            for p in a.include:
                if not _in(p, a.exclude):
                    add_phrase(a.name, p, "partial" if a.method == "partial" else "yes")
        for name, entry in a.regex.items():  # hand-written patterns win
            spec = entry if isinstance(entry, dict) else {"regex": entry}
            rx = spec["regex"]
            t = v.tables.setdefault(a.name, Table(a.name))
            if name in t.labels:
                t.labels[name].regex, t.labels[name]._rx = rx, None
                t.labels[name].note = "hand-written pattern (plan); " + t.labels[name].note
            else:
                v.add(a.name, name, rx, note="hand-written pattern (plan)")
            t.labels[name].must_match = list(spec.get("must_match") or [])
            t.labels[name].must_not_match = list(spec.get("must_not_match") or [])
            t.labels[name].cue, t.labels[name]._cue_rx = str(spec.get("cue", "") or ""), None
            t.labels[name].within = str(spec.get("within", "sentence") or "sentence")
            if spec.get("findable"):
                if spec["findable"] not in FINDABLE:
                    raise ValueError(f"{a.name}: {name}: findable must be one of {FINDABLE}, not {spec['findable']!r}")
                t.labels[name].findable = spec["findable"]
        if not v.tables[a.name].labels:
            v.tables.pop(a.name)
    if plan.agreement:
        v.tables.setdefault(AGREEMENT_TABLE, Table(AGREEMENT_TABLE))
        by_name = {fold(r["name"]): r for r in recs}
        for item in plan.agreement:
            r = by_name.get(fold(item))
            if r is not None:
                rx = draft_regex(r["spellings"])
                if rx:
                    lab = v.add(AGREEMENT_TABLE, r["name"], rx)
                    sources[lab.key] = (r["category"], r["name"])
            else:
                add_phrase(AGREEMENT_TABLE, item, "yes")
        if not v.tables[AGREEMENT_TABLE].labels:
            v.tables.pop(AGREEMENT_TABLE)
    return v.compile(), sources


def drop_unmatched(vocab: Vocabulary, texts: Mapping, tables: Sequence[str]) -> tuple[Vocabulary, list[str]]:
    """Remove labels in ``tables`` that match no answer in ``texts`` (e.g. a figure the n-grams
    found only as the end of a range, which :func:`~flashtopic.vocab.draft.figure_regex` does
    not count). A table left empty is removed. Returns (vocabulary, dropped label keys)."""
    dropped: list[str] = []
    for tname in [t for t in tables if t in vocab.tables]:
        t = vocab.tables[tname]
        for name, lab in list(t.labels.items()):
            if not any(lab.search(x) for x in texts.values()):
                del t.labels[name]
                dropped.append(lab.key)
        if not t.labels:
            vocab.tables.pop(tname)
    return vocab.compile(), dropped



# --------------------------------------------------------------------------- #
# 4. same thing, different words
# --------------------------------------------------------------------------- #
def same_key(name: str) -> str:
    """Key under which two labels are one by spelling alone: :func:`fold` (case, accents,
    punctuation) and a plural ``s`` dropped from each word (``Kraków`` = ``Krakow``,
    ``cell phones`` = ``cell phone``, ``Tokyo`` = ``tokyo``)."""
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
                    for w in fold(name).split())


def load_concepts(source) -> dict[str, dict]:
    """Shared concepts: one pattern per concept, for every vocabulary that has a label for it.
    ``source`` is a YAML/JSON path or a dict, laid out as::

        concepts:
          Older adults:
            regex: '\\bolder adults?\\b|\\bseniors?\\b|people (aged |over )65'
            aliases: [Seniors, Elderly people]          # other label names for the same concept
            must_match: [care for older adults]
            must_not_match: [senior manager]
          United Nations: '\\bunited nations\\b|\\b(?-i:UN)\\b'

    Returns {name: {regex, aliases, must_match, must_not_match}}. The concept list is the
    caller's, not the package's."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        text = p.read_text(encoding="utf-8")
        if p.suffix == ".json":
            source = json.loads(text)
        else:
            import yaml

            source = yaml.safe_load(text) or {}
    raw = source.get("concepts", source) if isinstance(source, dict) else {}
    out: dict[str, dict] = {}
    for name, spec in (raw or {}).items():
        spec = {"regex": spec} if isinstance(spec, str) else dict(spec)
        out[str(name)] = {"regex": str(spec["regex"]), "aliases": [str(x) for x in spec.get("aliases") or []],
                          "must_match": [str(x) for x in spec.get("must_match") or []],
                          "must_not_match": [str(x) for x in spec.get("must_not_match") or []]}
        re.compile(out[str(name)]["regex"], re.I)
    return out


def _concepts(x) -> dict[str, dict]:
    """``x`` as loaded by :func:`load_concepts` (a path, a raw dict, or already loaded)."""
    if isinstance(x, dict) and x and all(isinstance(v, dict) and "aliases" in v for v in x.values()):
        return x
    return load_concepts(x)


def fill_concepts(d: dict, concepts) -> dict:
    """A vocabulary dict with every label written as ``concept: <name>`` given that concept's
    pattern and examples (its own examples, ``cue``, ``scope`` and so on are kept). Unlike
    :func:`apply_concepts`, which matches labels to concepts by name, this is an explicit link in
    the file. A label with both ``concept`` and ``regex``, or an unknown concept, is an error."""
    import copy

    cs, d = _concepts(concepts), copy.deepcopy(d)
    for tname, spec in (d.get("tables") or {}).items():
        for name, lab in ((spec or {}).get("labels") or {}).items():
            if not isinstance(lab, dict) or "concept" not in lab:
                continue
            c = lab.pop("concept")
            if "regex" in lab:
                raise ValueError(f"{tname}: {name} has both a concept and a regex; keep one")
            if c not in cs:
                raise ValueError(f"{tname}: {name} uses the concept {c!r}, which the concepts file doesn't define")
            lab["regex"] = cs[c]["regex"]
            lab["note"] = "; ".join(x for x in [f"shared concept: {c}", lab.get("note")] if x)
            for k in ("must_match", "must_not_match"):
                if xs := _union([lab.get(k) or [], cs[c][k]]):
                    lab[k] = xs
    return d


def apply_concepts(vocab: Vocabulary, concepts, *, skip_tables: Sequence[str] = ()) -> tuple[Vocabulary, list]:
    """Give every label whose name is a concept (or one of its aliases, compared by
    :func:`same_key`) the concept's pattern and examples, so the same name is counted the same
    way in every vocabulary. A plan's own hand-written pattern wins over a concept. The label is
    marked as hand-written, so :func:`~flashtopic.vocab.checks.tighten` leaves it as it is.
    Returns (vocabulary, [(label key, concept)])."""
    cs = _concepts(concepts)
    index = {}
    for name, c in cs.items():
        for n in [name, *c["aliases"]]:
            index.setdefault(same_key(n), name)
    v = Vocabulary.from_dict(vocab.to_dict())
    used = []
    for lab in v.labels():
        if lab.table in skip_tables or "hand-written pattern (plan)" in lab.note:
            continue
        name = index.get(same_key(lab.name))
        if name is None:
            continue
        c = cs[name]
        lab.regex, lab._rx = c["regex"], None
        lab.note = "; ".join(x for x in [f"hand-written pattern (concept {name})", lab.note] if x)
        lab.must_match = _union([lab.must_match, c["must_match"]])
        lab.must_not_match = _union([lab.must_not_match, c["must_not_match"]])
        used.append((lab.key, name))
    return v.compile(), used


def consistency_report(vocabs: Mapping[str, Vocabulary], concepts=None) -> pd.DataFrame:
    """Labels with the same name (by :func:`same_key`, or one concept's aliases) in two or more
    vocabularies whose patterns differ: one row per name with the vocabularies, the label names,
    the number of distinct patterns and the patterns themselves (``vocabulary: pattern``, one per
    line). With ``concepts``, a ``concept`` column names the concept and ``off_concept`` lists the
    vocabularies whose pattern is not the concept's."""
    cs = _concepts(concepts) if concepts is not None else {}
    alias = {same_key(n): same_key(name) for name, c in cs.items() for n in [name, *c["aliases"]]}
    concept_of = {same_key(name): name for name in cs}
    by: dict[str, list] = {}
    for vname, v in vocabs.items():
        for lab in v.labels():
            k = same_key(lab.name)
            by.setdefault(alias.get(k, k), []).append((vname, lab))
    rows = []
    for k, items in by.items():
        pats = {lab.regex for _, lab in items}
        if len({vn for vn, _ in items}) < 2 or len(pats) < 2:
            continue
        concept = concept_of.get(k, "")
        rows.append({
            "name": items[0][1].name, "vocabularies": ", ".join(dict.fromkeys(vn for vn, _ in items)),
            "labels": "; ".join(dict.fromkeys(f"{lab.key}" for _, lab in items)), "n_patterns": len(pats),
            "patterns": "\n".join(f"{vn}: {lab.regex}" for vn, lab in items),
            **({"concept": concept,
                "off_concept": ", ".join(dict.fromkeys(vn for vn, lab in items if lab.regex != cs[concept]["regex"]))
                if concept else ""} if cs else {}),
        })
    cols = ["name", "vocabularies", "labels", "n_patterns", "patterns"] + (["concept", "off_concept"] if cs else [])
    return pd.DataFrame(rows, columns=cols).sort_values("n_patterns", ascending=False, kind="stable").reset_index(drop=True)


def merge_same(
    vocab: Vocabulary,
    groups: Sequence[Sequence[str]] = (),
    sources: Mapping | None = None,
) -> tuple[Vocabulary, dict, list[tuple[str, list[str]]]]:
    """Merge labels in a table that are the same thing: those with the same :func:`same_key`, and
    those listed together in ``groups`` (label names, e.g. a plan's ``same``; a group applies in
    every table holding two or more of its names). The merged label keeps the first name (a
    group's first listed name; otherwise the first in table order), the position of the first
    label in table order, and the alternatives of all its labels' regexes. Labels with different
    scopes or cues are not merged. ``sources`` (label key → (category, name)) is carried over: a merged
    label's entry becomes the list of its labels' sources. Returns (vocabulary, sources, merged:
    [(kept key, [merged names])])."""
    from flashtopic.vocab.checks import _src_list, alternatives

    v = Vocabulary.from_dict(vocab.to_dict())
    src = dict(sources or {})
    log: list[tuple[str, list[str]]] = []
    listed = [[fold(x) for x in g] for g in groups if len(g) > 1]
    for t in v.tables.values():
        names = list(t.labels)
        parent = {n: n for n in names}

        def root(n: str) -> str:
            while parent[n] != n:
                n = parent[n]
            return n

        def join(a: str, b: str) -> None:
            ra, rb = root(a), root(b)
            if ra != rb and t.labels[a].scope == t.labels[b].scope and t.labels[a].cue == t.labels[b].cue:
                parent[rb] = ra

        by_key: dict[str, str] = {}
        for n in names:
            k = same_key(n)
            if k in by_key:
                join(by_key[k], n)
            else:
                by_key[k] = n
        for g in listed:
            hit = [n for f in g for n in names if fold(n) == f]
            for n in hit[1:]:
                join(hit[0], n)
        members: dict[str, list[str]] = {}
        for n in names:
            members.setdefault(root(n), []).append(n)
        new: dict = {}
        for n in names:
            ms = members.get(root(n))
            if ms is None:
                continue
            if len(ms) == 1:
                new[n] = t.labels[n]
                continue
            del members[root(n)]
            g = next((g for g in listed if any(fold(m) in g for m in ms)), [])
            first = next((m for f in g for m in ms if fold(m) == f), ms[0])
            ordered = [first] + [m for m in ms if m != first]
            alts: list[str] = []
            for m in ordered:
                for a in alternatives(t.labels[m].regex):
                    if a not in alts:
                        alts.append(a)
            lab0 = t.labels[ordered[0]]
            lab = type(lab0)(t.name, first, "|".join(alts), lab0.scope,
                             "; ".join(x for x in ["same as: " + "; ".join(ordered[1:]), lab0.note] if x),
                             "partial" if any(t.labels[m].findable == "partial" for m in ms) else "yes",
                             _union(t.labels[m].must_match for m in ordered),
                             _union(t.labels[m].must_not_match for m in ordered), lab0.cue, lab0.within,
                             _union(t.labels[m].was for m in ordered))
            new[first] = lab
            srcs = [s for m in ordered for s in _src_list(src.pop(f"{t.name}: {m}", None))]
            if srcs:
                src[lab.key] = srcs if len(srcs) > 1 else srcs[0]
            log.append((lab.key, ordered[1:]))
        t.labels = new
    return v.compile(), src, log


def _union(lists) -> list[str]:
    out: list[str] = []
    for xs in lists:
        out += [x for x in xs if x not in out]
    return out


SAME_PROMPT = """\
These are the row labels of comparison tables of AI models' answers to {prompts}. Each label is
counted by a keyword search. Some labels in a table may be one thing in different words, which a
reader would count as one row: a synonym or an older and a newer term (Cell phone, Mobile phone),
a short and a full name (UN, United Nations), a name and its translation or abbreviation (NYC,
New York City), two phrasings of one group (Older adults, People over 65).

Do NOT group, even if related or often mentioned together:
- a broader and a narrower item (Students, Graduate students; Europe, France);
- two distinct concepts, above all legal or technical terms (misdemeanor, felony; weather,
  climate; virus, bacterium);
- a country, a government, a place and an institution or system (France, French government);
- a group of people and an event or policy (Farmers, the Farm Bill).
When unsure, leave the labels apart. Labels that differ only in spelling, case or plural merge
anyway; leave them out.

{tables}

Answer with YAML only, no prose and no code fence: a list of groups, each a list of labels copied
exactly from one table, the clearest label first. [] if none.
same:
  - [<label>, <label>, ...]
"""


def union_vocabularies(vocabs: Mapping[str, Vocabulary]) -> tuple[Vocabulary, dict[str, list[str]]]:
    """One vocabulary from several (e.g. one per prompt): labels with the same :func:`same_key`
    become one label, filed under the table of the first vocabulary that has it, with the
    alternatives of all their regexes. Returns (vocabulary, label key → names of the vocabularies
    it came from). Synonyms in different tables stay apart; apply :func:`merge_same` after."""
    from flashtopic.vocab.checks import alternatives

    out = Vocabulary()
    where: dict[str, str] = {}  # same_key → label key in out
    origin: dict[str, list[str]] = {}
    for name, v in vocabs.items():
        for lab in v.labels():
            k = same_key(lab.name)
            if k in where:
                tgt = out[where[k]]
                alts = alternatives(tgt.regex)
                tgt.regex = "|".join(alts + [x for x in alternatives(lab.regex) if x not in alts])
                tgt._rx = None
                tgt.must_match = _union([tgt.must_match, lab.must_match])
                tgt.must_not_match = _union([tgt.must_not_match, lab.must_not_match])
                if name not in origin[tgt.key]:
                    origin[tgt.key].append(name)
                continue
            new = out.add(lab.table, lab.name, lab.regex, scope=lab.scope, note=lab.note, findable=lab.findable,
                          must_match=lab.must_match, must_not_match=lab.must_not_match, cue=lab.cue,
                          within=lab.within)
            where[k] = new.key
            origin[new.key] = [name]
    return out.compile(), origin


def same_prompt(vocab: Vocabulary, prompts: Sequence[str], skip: Sequence[str] = ()) -> str:
    tables = "\n".join(f"[{t.name}] " + " | ".join(t.labels) for t in vocab.tables.values()
                       if t.name not in skip and len(t.labels) > 1)
    return SAME_PROMPT.format(prompts=" / ".join(f'"{p}"' for p in prompts), tables=tables)


def parse_same(text: str) -> list[list[str]]:
    import yaml

    body = re.sub(r"^```(?:ya?ml)?\s*|\s*```\s*$", "", text.strip())
    starts = [m.start() for m in re.finditer(r"^same:", body, re.M)]
    if starts:  # a draft, then "corrected final answer: same: ..." → the last block
        body = body[starts[-1]:]
    try:
        d = yaml.safe_load(body)
    except yaml.YAMLError:
        try:
            d = yaml.safe_load(_requote_flow_lists(body))
        except yaml.YAMLError as e:
            raise ValueError(f"same answer is not YAML: {e}") from e
    g = d.get("same") if isinstance(d, dict) else d
    if g is None:
        return []
    if not isinstance(g, list) or not all(isinstance(x, list) for x in g):
        raise ValueError("same answer is not a list of lists")
    return [[str(x) for x in grp] for grp in g if len(grp) > 1]


async def propose_same(vocab: Vocabulary, prompts: Sequence[str], *, skip: Sequence[str] = (),
                       model: str = DEFAULT_PLAN_MODEL,
                       cache_path: str | Path | None = None, extra_body: dict | None = None) -> tuple[list[list[str]], float]:
    """One LLM call: groups of labels that are one thing in different words, for a plan's ``same``
    (to check and edit, then :func:`merge_same`). Tables in ``skip`` (e.g. figures tables, whose
    labels already merge by number) are left out. Returns (groups, cost). Raises :class:`PlanError`."""
    return await llm_yaml("You merge duplicate rows in comparison tables.", same_prompt(vocab, prompts, skip), parse_same,
                          model=model, cache_path=cache_path, max_tokens=4000, reasoning_tokens=None,
                          extra_body=extra_body, error=PlanError)


def run_propose_same(*args, **kw) -> tuple[list[list[str]], float]:
    return asyncio.run(propose_same(*args, **kw))
