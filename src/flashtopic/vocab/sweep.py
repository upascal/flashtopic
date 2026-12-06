"""LLM entity sweep: every surface spelling of the names, groups and key terms in each document.

The raw material for a controlled vocabulary. An LLM lists each *distinct surface form* in a
document, copied exactly as written (case, diacritics, hyphens, plurals), with a category, a
suggested canonical name and, for groups, an optional role. It does **not** merge spellings:
that is :func:`flashtopic.vocab.draft.merge_spellings`' (and finally the human's) job. Every
surface form is checked against the document text; ones not found verbatim are kept but
flagged (``found = no``).

The categories (with the examples that steer the LLM), the roles and the corpus description
come from the :class:`~flashtopic.config.Workspace` (``entity_categories``, ``entity_roles``,
``corpus_topic``), not from this module, so the prompt carries no domain of its own.

Results are cached one JSONL line per (extractor model, prompt hash, doc): change the prompt
or the categories and the hash changes, so nothing stale is reused. The line format
(``extractor``, ``prompt``, ``doc_id``, ``entities``, ``cost``) also reads caches written with
``doc_idx`` instead of ``doc_id``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping

import pandas as pd
from pydantic import BaseModel, create_model

from flashtopic import llm
from flashtopic.config import DEFAULT_ENTITY_CATEGORIES

DEFAULT_SWEEP_MODEL = "anthropic/claude-haiku-5.5"
_MD = re.compile(r"[*#_`]+")


# --------------------------------------------------------------------------- #
# Prompt + response model
# --------------------------------------------------------------------------- #
def sweep_system_prompt(
    *, corpus_topic: str = "", categories: Mapping[str, str] | None = None, roles: tuple[str, ...] = ()
) -> str:
    """The sweep's system prompt. ``corpus_topic`` describes what the documents are (e.g.
    'AI models' answers to "Who invented the telephone?"')."""
    cats = dict(categories or DEFAULT_ENTITY_CATEGORIES)
    what = f" from {corpus_topic}" if corpus_topic else " from a document"
    rules = [
        "- List each DISTINCT surface form once per document, copied character for character as it "
        "appears: same capitalization, diacritics, hyphens, apostrophes, plural or singular. If the text "
        "writes two spellings of one thing, list both. Do not fix spellings, expand abbreviations or "
        "merge variants.",
        "- Take the shortest span that names the thing (drop counts and modifiers that are not part of "
        "the name). Drop leading articles unless part of the name, and strip markdown (**, *, #).",
        "- An abbreviation and its expansion are separate surface forms.",
        "- canonical: your best standard name for the thing. Keep it short.",
    ]
    if roles:
        rules.append(
            "- role (groups only): " + ", ".join(r for r in roles) + " — the role the text gives the "
            "group; n/a for every other category.")
    rules.append("- Leave out numbers, dates and filler words (\"people\", \"many\", \"about\").")
    return (
        f"You extract named entities, group terms and key terms{what}. The output builds keyword "
        "lists, so spelling matters more than meaning.\n\nRules:\n" + "\n".join(rules)
        + "\n\nCategories:\n" + "\n".join(f"- {k}: {v}" for k, v in cats.items())
    )


def response_model(categories: Mapping[str, str] | None = None, roles: tuple[str, ...] = ()) -> type[BaseModel]:
    """Pydantic model with the categories (and roles) as enums, for JSON-schema output."""
    cats = tuple(categories or DEFAULT_ENTITY_CATEGORIES)
    fields: dict = {
        "surface": (str, ...),
        "category": (Literal[cats], ...),  # type: ignore[valid-type]
        "canonical": (str, ...),
    }
    if roles:
        fields["role"] = (Literal[tuple(roles) + ("n/a",)], ...)  # type: ignore[valid-type]
    entity = create_model("Entity", **fields)
    return create_model("Entities", entities=(list[entity], ...))


def prompt_hash(system: str, model_cls: type[BaseModel]) -> str:
    return hashlib.sha256((system + json.dumps(model_cls.model_json_schema(), sort_keys=True)).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def load_cache(path: str | Path, *, extractor: str | None = None, prompt: str | None = None) -> dict:
    """``{doc_id: entity list}`` from a sweep cache, filtered to one extractor / prompt hash.

    Later lines win, so a re-run of a doc replaces the earlier one.
    """
    out: dict = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if extractor is not None and r.get("extractor") != extractor:
            continue
        if prompt is not None and r.get("prompt") != prompt:
            continue
        out[r["doc_id"] if "doc_id" in r else r["doc_idx"]] = r["entities"]
    return out


@dataclass
class SweepResult:
    entities: dict  # {doc_id: [{surface, category, canonical, role?}, ...]}
    prompt: str  # prompt hash
    extractor: str
    asked: int = 0
    cost: float = 0.0
    failed: list = field(default_factory=list)  # [(doc_id, error)]


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
async def sweep_docs(
    texts: Mapping,
    *,
    ws=None,
    corpus_topic: str | None = None,
    categories: Mapping[str, str] | None = None,
    roles: tuple[str, ...] | None = None,
    model: str = DEFAULT_SWEEP_MODEL,
    cache_path: str | Path | None = None,
    max_tokens: int = 16000,
) -> SweepResult:
    """Sweep ``texts`` (``{doc_id: text}``), skipping docs already in the cache.

    Settings come from ``ws`` (a Workspace) unless given explicitly. Failed docs are left out
    of the cache and retried on the next call.
    """
    corpus_topic = corpus_topic if corpus_topic is not None else (ws.corpus_topic if ws else "")
    categories = categories or (ws.entity_categories if ws else DEFAULT_ENTITY_CATEGORIES)
    roles = tuple(roles if roles is not None else (ws.entity_roles if ws else ()))
    system = sweep_system_prompt(corpus_topic=corpus_topic, categories=categories, roles=roles)
    Model = response_model(categories, roles)
    phash = prompt_hash(system, Model)

    done = load_cache(cache_path, extractor=model, prompt=phash) if cache_path else {}
    todo = [(d, t) for d, t in texts.items() if d not in done]
    res = SweepResult(entities={d: done[d] for d in texts if d in done}, prompt=phash, extractor=model,
                      asked=len(todo))

    async def one(doc_id, text):
        parsed, raw = await llm.call_llm_structured(system, "Document:\n" + text, model, Model,
                                                     temperature=0.0, max_tokens=max_tokens)
        res.cost += raw.cost_usd
        if parsed is None:
            res.failed.append((doc_id, raw.error))
            return
        ents = [e.model_dump() for e in parsed.entities]
        res.entities[doc_id] = ents
        if cache_path:
            row = {"extractor": model, "prompt": phash, "doc_id": doc_id, "entities": ents, "cost": raw.cost_usd}
            with open(cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    await asyncio.gather(*(one(d, t) for d, t in todo))
    return res


def run_sweep(texts: Mapping, **kw) -> SweepResult:
    """Sync wrapper around :func:`sweep_docs`."""
    return asyncio.run(sweep_docs(texts, **kw))


# --------------------------------------------------------------------------- #
# Compile: mentions + vocabulary tables
# --------------------------------------------------------------------------- #
# letters with no decomposed form, so NFKD alone would turn them into spaces ("Chełmno")
_FOLD_LETTERS = str.maketrans({"ł": "l", "ø": "o", "đ": "d", "ð": "d", "þ": "th", "æ": "ae", "œ": "oe", "ı": "i"})


def fold(s: str) -> str:
    """Spelling-insensitive key: casefolded, no diacritics, punctuation → single spaces."""
    s = unicodedata.normalize("NFKD", s.casefold().translate(_FOLD_LETTERS))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", s.replace("’", "'")).strip()


def found(surface: str, text: str) -> str:
    """yes = verbatim in the text, case = only case-insensitively, no = not at all."""
    if surface in text:
        return "yes"
    return "case" if surface.casefold() in text.casefold() else "no"


def compile_mentions(entities: Mapping, texts: Mapping, groups: Mapping | None = None) -> pd.DataFrame:
    """One row per (doc, category, surface form): doc_id, group, category, surface, canonical,
    role, found. Markdown is stripped from surfaces; duplicates within a doc are dropped."""
    rows = []
    for d, ents in entities.items():
        if d not in texts:
            continue
        seen = set()
        for e in ents:
            s = _MD.sub("", e.get("surface", "")).strip()
            cat = e.get("category", "")
            if not s or (cat, s) in seen:
                continue
            seen.add((cat, s))
            rows.append({"doc_id": d, "group": (groups or {}).get(d, ""), "category": cat, "surface": s,
                         "canonical": (e.get("canonical") or s).strip(), "role": e.get("role", "n/a"),
                         "found": found(s, texts[d])})
    cols = ["doc_id", "group", "category", "surface", "canonical", "role", "found"]
    return pd.DataFrame(rows, columns=cols)


def compile_vocab(mentions: pd.DataFrame, group_order: list[str] | None = None) -> pd.DataFrame:
    """One row per (category, canonical, surface): n_docs, n_groups, roles, not_found, fold key,
    an example doc and the per-group doc counts. Sorted by category, then by the canonical
    name's total doc count."""
    if mentions.empty:
        return pd.DataFrame(columns=["category", "canonical", "surface", "fold", "n_docs", "n_groups",
                                     "roles", "not_found", "example_doc"])
    groups = group_order or sorted(g for g in mentions["group"].unique() if g)
    rows = []
    for (cat, can, sur), ms in mentions.groupby(["category", "canonical", "surface"], sort=False):
        per = Counter(ms["group"])
        rows.append({"category": cat, "canonical": can, "surface": sur, "fold": fold(sur),
                     "n_docs": ms["doc_id"].nunique(), "n_groups": len([g for g in per if g]),
                     "roles": "/".join(sorted(set(ms["role"]) - {"n/a", ""})),
                     "not_found": int((ms["found"] == "no").sum()), "example_doc": ms["doc_id"].iloc[0],
                     **{g: per.get(g, 0) for g in groups}})
    df = pd.DataFrame(rows)
    total = df.groupby(["category", "canonical"])["n_docs"].transform("sum")
    df = df.assign(_t=-total, _n=-df["n_docs"]).sort_values(["category", "_t", "canonical", "_n"])
    return df.drop(columns=["_t", "_n"]).reset_index(drop=True)


def role_counts(mentions: pd.DataFrame) -> dict:
    """``{(category, canonical): Counter(role)}`` — handy for checking the role split."""
    out: dict = defaultdict(Counter)
    for r in mentions.itertuples():
        out[(r.category, r.canonical)][r.role] += 1
    return dict(out)
