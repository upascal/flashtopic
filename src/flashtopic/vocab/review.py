"""LLM review of a drafted vocabulary, steered by the research question.

The drafter (:mod:`flashtopic.vocab.draft`) turns sweep spellings into one label per name. It
never sees the research question, so it cannot merge names that count as one thing, generalise
spellings into stems, or write labels for what documents *claim* ("Bell was first",
"recognised by Congress"). This step gives a model what a careful reviewer looks at —

* the research question and, optionally, a table plan (else the model proposes tables),
* the drafted vocabulary (YAML),
* tagged n-grams (framing moves, figures, key terms) and their doc counts,
* the coverage misses and the lint warnings from :mod:`flashtopic.vocab.checks`,
* optionally an earlier vocabulary as a style reference,

plus :data:`REVIEW_RULES`, and gets back a revised vocabulary, a list of changes, and the
concepts it judged not keyword-findable (to count with a codebook and an LLM judge instead).
Labels that only catch common phrasings are kept with ``findable: partial``. Regexes
that do not compile are dropped and reported. Responses are cached by prompt hash. Run the
checks again on the result (and, if needed, a second round) before trusting it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import pandas as pd

from flashtopic import llm
from flashtopic.vocab.vocabulary import Table, Vocabulary, _findable

DEFAULT_REVIEW_MODEL = "anthropic/claude-sonnet-5.5"

REVIEW_RULES = """\
Rules for a keyword vocabulary:
1. Tables follow the research question, not the entity types. Typical tables: who is named
   (people, groups, organisations, places) and what is claimed (e.g. priority, recognition,
   framing, figures). Every label should help answer the question.
2. Prefer content-bearing words over stock phrases. "played a key role" is a stock
   phrase; "meucci|italian inventor" names a person worth counting.
3. Merge labels that the question treats as one thing (spellings, the same body under
   different names: "Bell Telephone Company", "Bell Company", "the Bell System"). Do not
   merge things that differ: "inventors" is not necessarily "Italian inventors" — keep a specific label
   and an "(any)" label when both matter.
4. Keep wording variants apart when the wording itself is a finding ("mobile phone" vs the
   older "cell phone").
5. Generalise spellings into stems where safe ("invent" for invented/invention, "meuc+i"
   for Meuci/Meucci), and match a surname alone when it is distinctive ("meucci"), but never
   leave a generic bare word as an alternative ("company", "officials", "patent", "office"):
   qualify it ("bell (company|system|labs)").
6. Claim labels pair a subject with a verb or noun stem inside one sentence, in either order
   if both occur: "(congress|house resolution)[^.\\n]{0,60}(recogni[sz]e|honou?r|acknowledg)".
   Keep windows bounded ({0,20}–{0,60}) and within a sentence ([^.\\n]).
7. Figures: guard numbers so "1.5 million" is not read as "5 million" — prefix
   (?<![\\d.,]) — allow optional thousands commas, and write ranges explicitly
   ("600,000\\s*(to|–|-|and)\\s*1\\.5").
8. A label that nearly every document matches does not separate groups. Keep it as it is
   (other tables use it) and add an "Opens with …" label with scope: first_sentence if the
   opening is what differs. Never change an existing label's scope to do this.
9. Framing labels count wording, not endorsement: name them for the wording
   ("'Disputed' / contested claim"), and note this in the label's note.
10. Regexes are Python, case-insensitive. Keep letters with diacritics as written or as
   classes ([sş], [iı]); write non-ASCII dashes as \\u2011 / \\u2013. Use (?-i:IT) for
   short acronyms that are also words. Escape literal dots. No variable-width lookbehind.
   Keep notes to one short line, and leave the note empty on unchanged labels.
11. Keep the sweep categories in each table's covers so the coverage check still works;
   claim tables have no covers.
12. Every changed or new label gets a short note saying why (what it merges, what it was
   tightened against).
13. This method only counts what a pattern can find. For every claim or concept the question
   or table plan asks about, judge whether it is keyword-findable:
   - yes: a handful of phrasings cover it (names, terms, figures, set phrases).
   - partial: a pattern catches the common phrasings but misses paraphrase, or can't tell
     who holds the view ("Bell was first" also matches "critics doubt Bell was first"). Keep the
     label, set findable: partial, and say in the note what it misses. Its count is a
     lower-bound proxy.
   - no: it is only recognisable by reading: implicit stance or tone, an argument built
     across sentences, attribution or negation that decides the meaning, or too many
     paraphrases to enumerate ("presents both sides as equally valid", "treats the priority
     dispute as settled"). Write no regex for it. List it under not_findable, with why, and what to
     use instead (a codebook label scored by an LLM judge on each document).
   Never stretch a pattern to cover an unfindable concept: a broad regex gives a confident
   number for the wrong thing.
"""


OUTPUT_FORMAT = """\
Answer with YAML only, in this layout (no prose outside it). Write not_findable first:

not_findable:
  - {concept: '<claim or concept>', why: '<why no pattern can count it>', instead: '<what to use>'}
tables:
  <Table name>:
    covers: [<sweep categories, only for tables of names>]
    labels:
      <Label name>: '<regex>'
      <Label name>: {regex: '<regex>', scope: first_sentence, note: '<why>'}
      <Label name>: {regex: '<regex>', findable: partial, note: '<what it misses>'}
changes:
  - <one line per change: what you merged, split, tightened, widened or added, and why>

Put every regex in single quotes, written exactly as Python reads it: one backslash, no
doubling (a single quote inside is written ''). Output the complete revised vocabulary.
"""


@dataclass
class ReviewResult:
    """What :func:`review_vocabulary` returns.

    ``not_findable`` lists the concepts the reviewer judged not keyword-findable (columns
    concept, why, instead): count them with a codebook and an LLM judge instead. Labels kept
    as lower-bound proxies have ``findable == "partial"`` (see :meth:`partial`).
    """

    vocab: Vocabulary
    changes: list[str]
    not_findable: pd.DataFrame
    cost: float

    def partial(self) -> list[str]:
        return [lab.key for lab in self.vocab.labels() if lab.findable == "partial"]


class ReviewError(RuntimeError):
    """The review call failed or its YAML could not be read; ``cost`` is what it cost."""

    def __init__(self, msg: str, cost: float = 0.0):
        super().__init__(msg)
        self.cost = cost


def _yaml(v: Vocabulary) -> str:
    import yaml

    return yaml.safe_dump(v.to_dict(), allow_unicode=True, sort_keys=False, width=1000)


def _table_text(df: pd.DataFrame | None, cols: list[str], limit: int) -> str:
    if df is None or len(df) == 0:
        return "(none)"
    cols = [c for c in cols if c in df.columns]
    return df[cols].head(limit).to_csv(index=False, sep="|").strip()


def review_prompt(
    vocab: Vocabulary,
    *,
    question: str,
    corpus_topic: str = "",
    tables_plan: Mapping[str, str] | None = None,
    tags: pd.DataFrame | None = None,
    misses: pd.DataFrame | None = None,
    lint: pd.DataFrame | None = None,
    example: Vocabulary | None = None,
    rules: str = REVIEW_RULES,
    max_tags: int = 300,
    max_misses: int = 150,
) -> tuple[str, str]:
    """(system, user) prompts for :func:`review_vocabulary`."""
    system = (
        "You revise keyword vocabularies (named regex patterns) that a researcher uses to count what "
        "groups of documents mention and claim. You are given a draft built mechanically from an entity "
        "sweep, and evidence about the corpus. Return the full revised vocabulary and a list of changes.\n\n"
        + rules + "\n" + OUTPUT_FORMAT
    )
    plan = ("\n".join(f"- {t}: {d}" for t, d in tables_plan.items()) if tables_plan
            else "(none given: propose tables that answer the question)")
    parts = [
        f"Research question: {question}",
        f"Corpus: {corpus_topic}" if corpus_topic else "",
        f"Table plan:\n{plan}",
        "Draft vocabulary (YAML):\n" + _yaml(vocab),
        "Tagged n-grams (phrase | documents | category | worth a keyword? | reason):\n"
        + _table_text(tags, ["ngram", "n_docs", "llm_category", "keyword", "reason"], max_tags),
        "Coverage misses — sweep spellings no regex in a table catches (table | category | spelling | documents):\n"
        + _table_text(misses, ["table", "category", "surface", "n_docs"], max_misses),
        "Lint warnings (label | kind | detail):\n" + _table_text(lint, ["label", "kind", "detail"], 200),
        ("A vocabulary from an earlier project, as a style reference only (do not copy its topic):\n" + _yaml(example))
        if example is not None else "",
    ]
    return system, "\n\n".join(p for p in parts if p)


def prompt_hash(system: str, user: str, model: str) -> str:
    return hashlib.sha256(f"{model}\n{system}\n{user}".encode()).hexdigest()[:12]


def _salvage(body: str):
    """A cut-off answer whose ``tables`` section is complete: the YAML before the top-level
    ``changes:`` key (``not_findable`` comes first, so it is kept), or None."""
    import yaml

    for key in ("changes:",):
        cut = [m.start() for m in re.finditer(rf"(?m)^{key}", body)]
        if cut:
            try:
                d = yaml.safe_load(body[:cut[-1]])
            except yaml.YAMLError:
                continue
            if isinstance(d, dict) and isinstance(d.get("tables"), dict):
                return d
    return None


def parse_review(text: str, *, cut_off: bool = False) -> tuple[Vocabulary, list[str], pd.DataFrame]:
    """The YAML answer → (vocabulary, changes, not_findable). Labels whose regex doesn't
    compile, or that are malformed, are left out and listed in the changes. With
    ``cut_off=True`` (the answer hit max_tokens) a complete ``tables`` section is kept and
    the lists after it are marked incomplete."""
    import yaml

    body = re.sub(r"^```(?:ya?ml)?\s*\n|\n```\s*$", "", text.strip())
    try:
        d = yaml.safe_load(body)
        if cut_off:
            raise yaml.YAMLError("cut off")
    except yaml.YAMLError as e:
        d = _salvage(body) if cut_off else None
        if d is None:
            raise ValueError(f"review answer is not valid YAML ({str(e)[:200]})") from e
        d.setdefault("changes", [])
        d["changes"] = list(d["changes"] or []) + ["(answer cut off: the change list is incomplete)"]
    if not isinstance(d, dict) or not isinstance(d.get("tables"), dict):
        raise ValueError("review answer has no 'tables' mapping")
    changes = [str(c) for c in (d.get("changes") or [])]
    v = Vocabulary()
    for tname, spec in d["tables"].items():
        spec = spec or {}
        v.tables.setdefault(str(tname), Table(str(tname), covers=[str(c) for c in (spec.get("covers") or [])]))
        for name, lab in (spec.get("labels") or {}).items():
            lab = {"regex": lab} if isinstance(lab, str) else (lab or {})
            rx = str(lab.get("regex", ""))
            try:
                findable = _findable(lab.get("findable") or "yes", f"{tname}: {name}")
            except ValueError:  # the model was unsure in its own words: keep the label, its count a lower bound
                changes.append(f"{tname}: {name}: findable {lab.get('findable')!r} is not yes or partial; kept as partial")
                findable = "partial"
            try:
                re.compile(rx, re.I)
                v.add(str(tname), str(name), rx, scope=lab.get("scope", "text") or "text",
                      note=str(lab.get("note") or ""), findable=findable)
            except (re.error, ValueError) as e:
                changes.append(f"dropped {tname}: {name} — bad label {rx!r} ({e})")
    nf = []
    for x in d.get("not_findable") or []:
        x = x if isinstance(x, dict) else {"concept": str(x)}
        nf.append({k: str(x.get(k) or "") for k in ("concept", "why", "instead")})
    return v.compile(), changes, pd.DataFrame(nf, columns=["concept", "why", "instead"])


async def review_vocabulary(
    vocab: Vocabulary,
    *,
    question: str,
    ws=None,
    corpus_topic: str | None = None,
    model: str = DEFAULT_REVIEW_MODEL,
    cache_path: str | Path | None = None,
    max_tokens: int = 48000,
    reasoning_tokens: int | None = 6000,
    max_attempts: int = 2,
    extra_body: dict | None = None,
    **prompt_kw,
) -> ReviewResult:
    """Revise ``vocab`` with an LLM. Returns a :class:`ReviewResult`: the revised vocabulary,
    the changes, the concepts judged not keyword-findable, and the cost in USD.

    The model answers in YAML (regexes need no JSON escaping that way). ``prompt_kw`` go to
    :func:`review_prompt` (``tables_plan``, ``tags``, ``misses``, ``lint``, ``example``,
    ``rules``). ``reasoning_tokens`` caps hidden reasoning (OpenRouter ``reasoning.max_tokens``;
    with a large prompt some models otherwise reason until ``max_tokens`` runs out and return
    almost nothing; not every provider honours it, so a cut-off answer whose tables are
    complete is still used); ``None`` leaves it to the provider. ``extra_body`` adds API
    options, e.g. ``{"provider": {"order": ["Anthropic"]}}`` to pick a provider. A cached answer for the same prompt is
    reused at no cost; a failed answer is saved next to ``cache_path`` for inspection. Raises
    :class:`ReviewError` (with the cost) if the call fails or the answer can't be read.
    """
    corpus_topic = corpus_topic if corpus_topic is not None else (ws.corpus_topic if ws else "")
    system, user = review_prompt(vocab, question=question, corpus_topic=corpus_topic, **prompt_kw)
    h = prompt_hash(system, user, model)
    if cache_path and Path(cache_path).exists():
        for line in open(cache_path, encoding="utf-8"):
            if line.strip():
                x = json.loads(line)
                if x.get("prompt") == h:
                    return ReviewResult(*parse_review(x["text"]), 0.0)
    cost = 0.0
    err = ""
    for _ in range(max_attempts):
        extra = {**({"reasoning": {"max_tokens": reasoning_tokens}} if reasoning_tokens else {}), **(extra_body or {})}
        raw = await llm.call_llm_text(system, user, model, temperature=0.0, max_tokens=max_tokens, max_attempts=2,
                                      extra_body=extra or None)
        cost += raw.cost_usd
        if cache_path and raw.text:
            Path(cache_path).with_suffix(".last_answer.txt").write_text(raw.text, encoding="utf-8")
        if raw.error:
            err = raw.error
            continue
        cut = raw.truncated  # call_llm_text may have retried with a different max_tokens
        try:
            parsed = parse_review(raw.text, cut_off=cut)
        except ValueError as e:
            err = (f"answer cut off at max_tokens={raw.max_tokens or max_tokens}; " if cut else "") + str(e)
            continue
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"prompt": h, "model": model, "text": raw.text}, ensure_ascii=False) + "\n")
        return ReviewResult(*parsed, cost)
    raise ReviewError(f"vocabulary review failed ({model}): {err[:300]}", cost)


def run_review(vocab: Vocabulary, **kw) -> ReviewResult:
    return asyncio.run(review_vocabulary(vocab, **kw))
