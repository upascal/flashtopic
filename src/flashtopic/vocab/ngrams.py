"""N-gram tables for picking keywords and checking the sweep missed nothing.

* :func:`ngram_table` — 1- to 4-grams in at least ``min_docs`` documents (markdown stripped,
  counted case-insensitively, shown in their most common spelling, no stopword at either
  end), with per-group doc counts and the **spread** across any grouping column (e.g.
  ``model``): Cramér's V of group × uses-it, the heaviest user and its rate.
* :func:`sweep_match` — tags each n-gram with the entity sweep's category when it *is* a
  surface form (``exact``) or sits inside one (``part``).
* :func:`distinctive_by_group` — :func:`flashtopic.label.terms.distinctive_terms` (log-odds by
  default) one-vs-rest for each value of a grouping column, with documents as the units:
  "cluster" generalised to any grouping.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from flashtopic.label.terms import distinctive_terms

STOP = frozenset("""a an the and or of in on at to for by with from as is are was were be been being this that
these those it its their they them he she his her we our you your i not no but if so than then also which who
whom whose what when where while about around approximately roughly some many most more other such into over
during between including include includes among each all any both up out per vs""".split())
# any script's letters (Chełmno, Ustaše, T4 stay whole) or a number
TOKEN = re.compile(r"[^\W\d_][\w'’\-]*|\d[\d,.]*")
_SPLIT = re.compile(r"[.!?:;()\[\]\n]+")
_MD = re.compile(r"[*#_`>|]+")


def clean(text: str) -> str:
    return _MD.sub(" ", text)


def doc_ngrams(text: str, max_n: int = 4, stop: frozenset = STOP) -> tuple[Counter, dict]:
    """(term counts, {key: Counter(spellings)}) for one document; keys are lowercased."""
    tf, forms = Counter(), defaultdict(Counter)
    for sent in _SPLIT.split(clean(text)):
        toks = TOKEN.findall(sent)
        for n in range(1, max_n + 1):
            for i in range(len(toks) - n + 1):
                g = toks[i:i + n]
                if g[0].lower() in stop or g[-1].lower() in stop:
                    continue
                key = " ".join(g).lower()
                tf[key] += 1
                forms[key][" ".join(g)] += 1
    return tf, forms


def spread(per_group: Mapping[str, int], sizes: Mapping[str, int]) -> tuple[float, str, float]:
    """Cramér's V of group × (uses it / doesn't), the heaviest user and its share of docs.

    0 = every group uses it at the same rate; higher = some groups use it far more. Groups
    are the keys of ``sizes`` (pass only the groups that should count, e.g. big enough ones).
    """
    groups = [g for g in sizes if sizes[g] > 0]
    n = sum(sizes[g] for g in groups)
    tot = sum(per_group.get(g, 0) for g in groups)
    if not groups or tot in (0, n):
        return 0.0, "", 0.0
    chi = 0.0
    for g in groups:
        e1 = sizes[g] * tot / n
        e0 = sizes[g] - e1
        o1 = per_group.get(g, 0)
        chi += (o1 - e1) ** 2 / e1 + ((sizes[g] - o1) - e0) ** 2 / e0
    top = max(groups, key=lambda g: per_group.get(g, 0) / sizes[g])
    return round(float(np.sqrt(chi / n)), 3), top, round(per_group.get(top, 0) / sizes[top], 3)


def ngram_table(
    texts: Mapping,
    groups: Mapping | None = None,
    *,
    min_docs: int = 3,
    max_n: int = 4,
    spread_groups: Iterable[str] | None = None,
    stop: frozenset = STOP,
) -> pd.DataFrame:
    """N-grams in ≥ ``min_docs`` docs: ngram, n, n_docs, n_groups, spread, top_group, top_rate,
    then one doc-count column per group. ``spread_groups`` limits the spread to some groups
    (default all). Sorted by n_docs."""
    groups = groups or {}
    df, tf, forms, per = Counter(), Counter(), defaultdict(Counter), defaultdict(Counter)
    for d, text in texts.items():
        t, f = doc_ngrams(text, max_n, stop)
        tf.update(t)
        for k, c in f.items():
            forms[k].update(c)
        g = groups.get(d, "")
        for k in t:
            df[k] += 1
            per[k][g] += 1
    size = Counter(groups.get(d, "") for d in texts)
    names = sorted(g for g in size if g)
    use = list(spread_groups) if spread_groups is not None else names
    sizes = {g: size[g] for g in use}
    rows = []
    for k, n in df.items():
        if n < min_docs:
            continue
        v, top, rate = spread(per[k], sizes) if sizes else (0.0, "", 0.0)
        rows.append({"ngram": forms[k].most_common(1)[0][0], "n": tf[k], "n_docs": n,
                     "n_groups": len([g for g in per[k] if g]), "spread": v, "top_group": top, "top_rate": rate,
                     **{g: per[k].get(g, 0) for g in names}})
    cols = ["ngram", "n", "n_docs", "n_groups", "spread", "top_group", "top_rate", *names]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["n_docs", "ngram"], ascending=[False, True]).reset_index(drop=True)


def sweep_match(ngrams: pd.DataFrame, vocab: pd.DataFrame) -> pd.DataFrame:
    """Add sweep_category / sweep_canonical / sweep_match (exact | part | '') to an n-gram table.

    ``vocab`` is :func:`flashtopic.vocab.sweep.compile_vocab`'s table. ``part`` = the n-gram sits
    inside a longer surface form (word-bounded); the most frequent such form wins.
    """
    best: dict = {}
    for r in vocab.itertuples():
        k = str(r.surface).lower()
        if k not in best or r.n_docs > best[k][2]:
            best[k] = (r.category, r.canonical, int(r.n_docs))
    by_len = sorted(best, key=len)

    def one(ng: str) -> tuple[str, str, str]:
        k = ng.lower()
        if k in best:
            return best[k][0], best[k][1], "exact"
        pat = re.compile(rf"(^|[^a-z]){re.escape(k)}($|[^a-z])")
        hit = None
        for sk in by_len:
            if len(sk) > len(k) and k in sk and pat.search(sk):
                if hit is None or best[sk][2] > best[hit][2]:
                    hit = sk
        return (best[hit][0], best[hit][1], "part") if hit else ("", "", "")

    m = [one(ng) for ng in ngrams["ngram"]]
    out = ngrams.copy()
    out.insert(7, "sweep_category", [x[0] for x in m])
    out.insert(8, "sweep_canonical", [x[1] for x in m])
    out.insert(9, "sweep_match", [x[2] for x in m])
    return out


def distinctive_by_group(
    texts: Mapping,
    groups: Mapping,
    *,
    n_terms: int = 20,
    method: str = "log_odds",
    extra_stopwords: Iterable[str] | None = None,
    min_df: int = 2,
) -> dict[str, list[str]]:
    """Top distinctive uni/bigrams per group (one-vs-rest), documents as units.

    Reuses :func:`flashtopic.label.terms.distinctive_terms`; with ``min_df`` a term needs that many
    distinct documents in the group, so one verbose answer can't mint a term.
    """
    ids = list(texts)
    out = {}
    for g in sorted({groups[d] for d in ids if d in groups}):
        mem = [d for d in ids if groups.get(d) == g]
        sib = [d for d in ids if groups.get(d) != g]
        out[g] = distinctive_terms(
            [clean(texts[d]) for d in mem], [clean(texts[d]) for d in sib], n_terms=n_terms,
            extra_stopwords=extra_stopwords, method=method,
            member_doc_idxs=[[i] for i in range(len(mem))], min_df=min_df)
    return out
