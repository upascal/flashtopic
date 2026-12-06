"""Apply a vocabulary: per-document 0/1 matrix, shares by group, and the coverage check.

* :func:`match_matrix` — one row per document, one 0/1 column per ``"table: label"``. A
  document counts for a label if its regex matches at least once (case-insensitively), in
  the whole text or, for ``scope: first_sentence`` labels, in :func:`first_sentence` (and, for a
  label with a ``cue``, only where the cue is in the same sentence or clause).
* :func:`shares` — long table of hits / n / share per (table, label, group), plus pooled rows
  (``All`` by default, or any named pools of groups).
* :func:`coverage` — sweep spellings, in the categories a table ``covers``, that no regex in
  the table catches, so the vocabulary can be tightened.
"""

from __future__ import annotations

import re
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from flashtopic.vocab.vocabulary import Vocabulary

_HEADING = re.compile(r"\s*(#|---)")


def first_sentence(text: str) -> str:
    """The first sentence, skipping markdown headings and horizontal rules."""
    body = "\n".join(line for line in text.splitlines() if line.strip() and not _HEADING.match(line))
    return re.split(r"(?<=[.!?])\s|\n", body, maxsplit=1)[0]


def match_matrix(texts: Mapping, vocab: Vocabulary) -> pd.DataFrame:
    """0/1 int8 matrix, index = doc ids (in ``texts`` order), columns = ``vocab.keys()``."""
    labels = vocab.labels()
    ids = list(texts)
    X = np.zeros((len(ids), len(labels)), dtype=np.int8)
    for i, d in enumerate(ids):
        t = texts[d]
        lead = None
        for j, lab in enumerate(labels):
            if lab.scope == "first_sentence":
                lead = first_sentence(t) if lead is None else lead
                X[i, j] = lab.search(lead) is not None
            else:
                X[i, j] = lab.search(t) is not None
    return pd.DataFrame(X, index=pd.Index(ids, name="doc_id"), columns=[lab.key for lab in labels])


def shares(
    matrix: pd.DataFrame,
    groups: Mapping | None = None,
    *,
    pools: Mapping[str, Sequence[str]] | None = None,
    group_order: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Long table: table, label, group, n, hits, share.

    ``groups`` maps doc id → group (docs without one are only in pools). ``pools`` maps a
    pooled row name to the groups it pools (default ``{"All": every group}``; docs are pooled,
    not group means).
    """
    g = pd.Series([(groups or {}).get(d, "") for d in matrix.index], index=matrix.index)
    names = list(group_order) if group_order else sorted(x for x in g.unique() if x)
    pools = dict(pools) if pools is not None else {"All": names}
    parts = []
    for pname, members in pools.items():
        sub = matrix[g.isin(list(members)).to_numpy()]
        parts.append((pname, sub))
    for name in names:
        parts.append((name, matrix[(g == name).to_numpy()]))
    rows = []
    for col in matrix.columns:
        table, label = col.split(": ", 1)
        for gname, sub in parts:
            if len(sub) == 0:
                continue
            h = int(sub[col].sum())
            rows.append({"table": table, "label": label, "group": gname, "n": len(sub), "hits": h,
                         "share": round(h / len(sub), 4)})
    return pd.DataFrame(rows)


def share_grid(long: pd.DataFrame, table: str | None = None) -> pd.DataFrame:
    """Wide view of :func:`shares`: rows ``table: label``, columns groups, values share."""
    df = long if table is None else long[long["table"] == table]
    key = df["table"] + ": " + df["label"]
    out = df.assign(key=key).pivot(index="key", columns="group", values="share")
    return out.reindex(index=list(dict.fromkeys(key)), columns=list(dict.fromkeys(df["group"])))


def coverage(vocab: Vocabulary, sweep_vocab: pd.DataFrame, *, min_docs: int = 3) -> pd.DataFrame:
    """Sweep spellings (``compile_vocab`` rows) in a table's ``covers`` categories that no regex
    in that table matches, with at least ``min_docs`` docs: table, category, surface, n_docs."""
    rows = []
    for t in vocab.tables.values():
        if not t.covers:
            continue
        pats = [lab.pattern for lab in t.labels.values()]
        seen: dict = {}
        for r in sweep_vocab.itertuples():
            roles = str(getattr(r, "roles", "") or "").split("/")
            ok = any(r.category == c.partition(":")[0] and (not c.partition(":")[2] or c.partition(":")[2] in roles)
                     for c in t.covers)
            if ok:
                k = (r.category, r.surface)
                seen[k] = seen.get(k, 0) + int(r.n_docs)
        for (cat, s), n in sorted(seen.items(), key=lambda x: -x[1]):
            if n >= min_docs and not any(p.search(s) for p in pats):
                rows.append({"table": t.name, "category": cat, "surface": s, "n_docs": n})
    return pd.DataFrame(rows, columns=["table", "category", "surface", "n_docs"])
