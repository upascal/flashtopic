"""How often a label's matches mean what the label says: a random sample of matches, each in its
sentence, and an optional LLM (silver) judge.

* :func:`precision_sample` — up to ``per_label`` random matches per label (one per document),
  with the sentence around each and the match marked «». Free; :func:`~flashtopic.vocab.run_plan`
  writes one to ``precision_sample.csv``. Read it, or label it by hand (gold).
* :func:`judge_precision` — an LLM reads each sentence and says whether the match really is what
  the label means (``yes`` / ``no`` / ``unsure``), one call per label and batch. Two backends
  share one prompt and parser:

  - ``api`` (default): :mod:`flashtopic.llm` (OpenRouter or any OpenAI-compatible endpoint),
    cached by prompt hash, cost reported.
  - ``claude-cli``: the ``claude`` command line in headless mode (``claude -p --model <model>
    --output-format json``), e.g. on a Claude subscription; cached the same way, cost not reported.

  The model is the caller's choice. Verdicts are silver labels: check a few by hand.
* :func:`precision_summary` — per label: judged, yes, no, unsure and precision = yes / (yes + no).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from flashtopic import llm
from flashtopic.vocab.match import first_sentence
from flashtopic.vocab.vocabulary import _BOUND, Vocabulary

BACKENDS = ("api", "claude-cli")

JUDGE_SYSTEM = "You check keyword matches in texts. Answer with JSON only."

JUDGE_PROMPT = """\
A keyword search counts {corpus} under the label "{label}" in the table "{table}".{note}
Each sentence below is one match, with the matched words in «». For each, does the match really
refer to what the label means?
- yes: it does.
- no: it means something else: another sense of the word, part of a longer word or name, a
  different thing with a similar name, a number that belongs to another figure or range, or a
  mention where the label is about a stance the sentence does not take.
- unsure: the sentence alone can't tell.

Sentences:
{items}

Answer with a JSON list, one object per sentence, in order:
[{{"id": 1, "verdict": "yes", "reason": "<a few words>"}}, ...]
"""


def _sentence(text: str, a: int, b: int, width: int = 400) -> str:
    bound = _BOUND["sentence"]
    s = 0
    for x in bound.finditer(text, 0, a):
        s = x.end()
    e = bound.search(text, b)
    e = e.end() if e else len(text)
    s, e = max(s, a - width), min(e, b + width)
    return " ".join((text[s:a] + "«" + text[a:b] + "»" + text[b:e]).split())


def precision_sample(texts: Mapping, vocab: Vocabulary, *, per_label: int = 20, seed: int = 0,
                     labels: Sequence[str] | None = None, groups: Mapping | None = None) -> pd.DataFrame:
    """Random matches, at most ``per_label`` per label and one per document: label, doc_id,
    (group,) match, sentence (match in «»). Scope and cue are honoured, as in the tables."""
    rng = random.Random(seed)
    rows = []
    for lab in vocab.labels():
        if labels and lab.key not in labels:
            continue
        found = []
        for d, text in texts.items():
            t = first_sentence(text) if lab.scope == "first_sentence" else text
            ms = list(lab.matches(t))
            if ms:
                m = rng.choice(ms)
                found.append((d, t, m))
        for d, t, m in rng.sample(found, min(per_label, len(found))):
            rows.append({"label": lab.key, "doc_id": d, **({"group": groups.get(d)} if groups else {}),
                         "match": m.group(0), "sentence": _sentence(t, m.start(), m.end())})
    cols = ["label", "doc_id"] + (["group"] if groups else []) + ["match", "sentence"]
    return pd.DataFrame(rows, columns=cols)


def judge_prompt(label: str, table: str, sentences: Sequence[str], *, note: str = "",
                 corpus: str = "texts") -> str:
    items = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, 1))
    return JUDGE_PROMPT.format(corpus=corpus, label=label, table=table, items=items,
                               note=f" The label's note: {note}." if note else "")


def parse_verdicts(text: str, n: int) -> list[dict]:
    """``n`` verdicts from a judge answer, in order. Raises ValueError if it can't be read."""
    try:
        data = llm.parse_json_from_text(text)
    except Exception as e:  # noqa: BLE001 - any parse failure is a bad answer
        raise ValueError(f"judge answer is not JSON: {e}") from e
    if isinstance(data, dict):
        data = data.get("verdicts") or data.get("items") or [data]
    if not isinstance(data, list):
        raise ValueError("judge answer is not a list")
    by_id = {}
    for i, x in enumerate(data, 1):
        if isinstance(x, dict):
            k = int(x.get("id", i)) if str(x.get("id", i)).isdigit() else i
            v = str(x.get("verdict", "")).strip().lower()
            by_id[k] = {"verdict": v if v in ("yes", "no", "unsure") else "unsure", "reason": str(x.get("reason", ""))}
    if len(by_id) < n:
        raise ValueError(f"judge answered {len(by_id)} of {n} sentences")
    return [by_id.get(i, {"verdict": "unsure", "reason": "no answer"}) for i in range(1, n + 1)]


def _cache_lookup(cache_path, h: str) -> str | None:
    if cache_path and Path(cache_path).exists():
        for line in open(cache_path, encoding="utf-8"):
            if line.strip():
                x = json.loads(line)
                if x.get("prompt") == h:
                    return x["text"]
    return None


def _cache_store(cache_path, h: str, backend: str, model: str, text: str) -> None:
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"prompt": h, "backend": backend, "model": model, "text": text}, ensure_ascii=False) + "\n")


async def _call_api(prompt: str, model: str, extra_body: dict | None) -> tuple[str, float, str]:
    r = await llm.call_llm_text(JUDGE_SYSTEM, prompt, model, temperature=0.0, max_tokens=4000, extra_body=extra_body)
    return r.text, r.cost_usd, r.error or ""


async def _call_cli(prompt: str, model: str, cli: str, timeout: float) -> tuple[str, float, str]:
    proc = await asyncio.create_subprocess_exec(
        cli, "-p", "--model", model, "--output-format", "json",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(f"{JUDGE_SYSTEM}\n\n{prompt}".encode()), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        return "", 0.0, f"{cli} timed out after {timeout:.0f}s"
    if proc.returncode != 0:
        return "", 0.0, f"{cli} exited {proc.returncode}: {err.decode(errors='replace')[:200]}"
    try:
        res = json.loads(out.decode())
    except json.JSONDecodeError:
        return out.decode(errors="replace"), 0.0, ""
    if isinstance(res, dict) and res.get("is_error"):
        return "", 0.0, f"{cli}: {str(res.get('result', ''))[:200]}"
    return (res.get("result", "") if isinstance(res, dict) else str(res)), 0.0, ""


async def judge_precision(
    sample: pd.DataFrame,
    vocab: Vocabulary,
    *,
    model: str,
    backend: str = "api",
    corpus: str = "texts",
    batch: int = 20,
    concurrency: int = 4,
    cache_path: str | Path | None = None,
    extra_body: dict | None = None,
    cli: str = "claude",
    timeout: float = 300.0,
) -> tuple[pd.DataFrame, float]:
    """Judge a :func:`precision_sample`: returns (sample + verdict and reason columns, cost).
    One call per label and ``batch`` sentences; ``concurrency`` calls at a time. Answers are
    cached by a hash of backend, model and prompt, so a rerun costs nothing. ``corpus`` says
    what the texts are (e.g. ``'AI models\\' answers to "<prompt>"'``). Cost is 0 for
    ``claude-cli``. A batch whose answer can't be read is marked ``error``."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
    sem = asyncio.Semaphore(concurrency)
    jobs = []
    for key, g in sample.groupby("label", sort=False):
        lab = vocab[key]
        idx = list(g.index)
        for i in range(0, len(idx), batch):
            jobs.append((lab, idx[i:i + batch]))
    verdicts: dict = {}
    cost = 0.0

    async def run(lab, ids):
        nonlocal cost
        prompt = judge_prompt(lab.name, lab.table, list(sample.loc[ids, "sentence"]), note=lab.note, corpus=corpus)
        h = hashlib.sha256(f"{backend}\n{model}\n{JUDGE_SYSTEM}\n{prompt}".encode()).hexdigest()[:16]
        text = _cache_lookup(cache_path, h)
        fresh, err = text is None, ""
        if fresh:
            async with sem:
                if backend == "api":
                    text, c, err = await _call_api(prompt, model, extra_body)
                else:
                    text, c, err = await _call_cli(prompt, model, cli, timeout)
            cost += c
        if text and not err:
            try:
                vs = parse_verdicts(text, len(ids))
                if fresh:
                    _cache_store(cache_path, h, backend, model, text)
            except ValueError as e:
                err = str(e)
        if err or not text:
            vs = [{"verdict": "error", "reason": (err or "empty answer")[:200]}] * len(ids)
        for i, v in zip(ids, vs):
            verdicts[i] = v

    await asyncio.gather(*(run(lab, ids) for lab, ids in jobs))
    out = sample.copy()
    out["verdict"] = [verdicts.get(i, {}).get("verdict", "error") for i in out.index]
    out["reason"] = [verdicts.get(i, {}).get("reason", "") for i in out.index]
    return out, cost


def run_judge_precision(*args, **kw) -> tuple[pd.DataFrame, float]:
    """Synchronous :func:`judge_precision`."""
    return asyncio.run(judge_precision(*args, **kw))


def precision_summary(judged: pd.DataFrame) -> pd.DataFrame:
    """Per label: judged, yes, no, unsure, error, precision (yes / (yes + no)), lowest first."""
    rows = []
    for key, g in judged.groupby("label", sort=False):
        c = g["verdict"].value_counts()
        yes, no = int(c.get("yes", 0)), int(c.get("no", 0))
        rows.append({"label": key, "judged": len(g), "yes": yes, "no": no, "unsure": int(c.get("unsure", 0)),
                     "error": int(c.get("error", 0)),
                     "precision": round(yes / (yes + no), 3) if yes + no else float("nan")})
    cols = ["label", "judged", "yes", "no", "unsure", "error", "precision"]
    return pd.DataFrame(rows, columns=cols).sort_values("precision", kind="stable").reset_index(drop=True)
