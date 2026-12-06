"""LLM tags on an n-gram table: a category and "worth a keyword search?" (yes / maybe / no).

Takes the top n-grams of :func:`flashtopic.vocab.ngrams.ngram_table` by doc count and sends
them in batches with each one's doc count, the sweep category (if any) and an example
sentence. The categories come from ``Workspace.ngram_categories`` and the corpus description
from ``Workspace.corpus_topic``. Tags are cached one JSONL line per (prompt hash, n-gram).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Literal, Mapping

import pandas as pd
from pydantic import BaseModel, create_model

from flashtopic import llm
from flashtopic.config import DEFAULT_NGRAM_CATEGORIES

DEFAULT_TAG_MODEL = "anthropic/claude-haiku-5.5"
KEYWORD_ORDER = {"yes": 0, "maybe": 1, "no": 2, "": 3}


def tag_system_prompt(*, corpus_topic: str = "", categories: Mapping[str, str] | None = None) -> str:
    cats = dict(categories or DEFAULT_NGRAM_CATEGORIES)
    src = f"many documents: {corpus_topic}" if corpus_topic else "many documents"
    return (
        f"You sort phrases (n-grams) taken from {src}. A researcher will build keyword searches "
        "(regex patterns) from them to compare what different groups of documents mention.\n\n"
        "For each phrase give a category and keyword:\n"
        "- yes: worth its own keyword search, or a clear variant of one (a group, named thing, key "
        "concept, distinctive figure, or a framing move such as a hedge or a definition)\n"
        "- maybe: could help a search but is broad or overlaps another phrase\n"
        "- no: stock wording or a fragment\n"
        "and a reason of at most 12 words. Judge the phrase as used in its example sentence.\n\n"
        "Categories:\n" + "\n".join(f"- {k}: {v}" for k, v in cats.items())
    )


def response_model(categories: Mapping[str, str] | None = None) -> type[BaseModel]:
    cats = tuple(categories or DEFAULT_NGRAM_CATEGORIES)
    tag = create_model("Tag", id=(int, ...), category=(Literal[cats], ...),  # type: ignore[valid-type]
                       keyword=(Literal["yes", "maybe", "no"], ...), reason=(str, ...))
    return create_model("Tags", tags=(list[tag], ...))


def example_sentence(ngram: str, texts, width: int = 90) -> str:
    """The first context window around ``ngram`` in ``texts`` (an iterable of strings)."""
    pat = re.compile(rf"(?<![A-Za-z]){re.escape(ngram)}(?![A-Za-z])", re.I)
    for t in texts:
        t = re.sub(r"[*#_`>|]+", "", t)
        m = pat.search(t)
        if m:
            a, b = max(0, m.start() - width), min(len(t), m.end() + width)
            return re.sub(r"\s+", " ", t[a:b]).strip()
    return ""


def _load(path: Path | None, phash: str) -> dict:
    done = {}
    if path and Path(path).exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                x = json.loads(line)
                if x.get("prompt") == phash:
                    done[x["ngram"]] = x
    return done


async def tag_ngrams(
    ngrams: pd.DataFrame,
    texts: Mapping,
    *,
    ws=None,
    corpus_topic: str | None = None,
    categories: Mapping[str, str] | None = None,
    model: str = DEFAULT_TAG_MODEL,
    top: int = 2000,
    batch: int = 100,
    cache_path: str | Path | None = None,
    max_tokens: int = 12000,
) -> tuple[pd.DataFrame, float]:
    """Tag the ``top`` n-grams by n_docs; returns (table with llm_category, keyword, reason,
    example — sorted yes → maybe → no, then category, then doc count; cost in USD)."""
    corpus_topic = corpus_topic if corpus_topic is not None else (ws.corpus_topic if ws else "")
    categories = categories or (ws.ngram_categories if ws else DEFAULT_NGRAM_CATEGORIES)
    system = tag_system_prompt(corpus_topic=corpus_topic, categories=categories)
    Model = response_model(categories)
    phash = hashlib.sha256((system + json.dumps(Model.model_json_schema(), sort_keys=True)).encode()).hexdigest()[:12]

    rows = ngrams.sort_values("n_docs", ascending=False).head(top).copy()
    tx = list(texts.values())
    rows["example"] = [example_sentence(ng, tx) for ng in rows["ngram"]]
    done = _load(cache_path, phash)
    todo = [r for r in rows.to_dict("records") if r["ngram"].lower() not in done]
    cost = 0.0

    async def one(chunk: list[dict]):
        nonlocal cost
        lines = "\n".join(f"{i} | {r['ngram']} | {r['n_docs']} | {r.get('sweep_category') or '-'} | {r['example']}"
                          for i, r in enumerate(chunk))
        user = "Phrases (id | phrase | documents using it | entity-sweep category | example):\n" + lines
        parsed, raw = await llm.call_llm_structured(system, user, model, Model, temperature=0.0,
                                                     max_tokens=max_tokens)
        cost += raw.cost_usd
        if parsed is None:
            return
        new = []
        for t in parsed.tags:
            if 0 <= t.id < len(chunk):
                x = {"prompt": phash, "ngram": chunk[t.id]["ngram"].lower(), **t.model_dump()}
                done[x["ngram"]] = x
                new.append(x)
        if cache_path and new:
            with open(cache_path, "a", encoding="utf-8") as f:
                f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in new)

    await asyncio.gather(*(one(todo[i:i + batch]) for i in range(0, len(todo), batch)))
    t = [done.get(ng.lower(), {}) for ng in rows["ngram"]]
    rows["llm_category"] = [x.get("category", "") for x in t]
    rows["keyword"] = [x.get("keyword", "") for x in t]
    rows["reason"] = [x.get("reason", "") for x in t]
    rows = rows.assign(_k=rows["keyword"].map(KEYWORD_ORDER), _n=-rows["n_docs"])
    rows = rows.sort_values(["_k", "llm_category", "_n"]).drop(columns=["_k", "_n"]).reset_index(drop=True)
    return rows, cost


def run_tag(ngrams: pd.DataFrame, texts: Mapping, **kw) -> tuple[pd.DataFrame, float]:
    return asyncio.run(tag_ngrams(ngrams, texts, **kw))
