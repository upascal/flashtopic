"""Curate a balanced answer set: drop rows by rule, then keep each model's first N.

Rules are plain dicts (so they can live in a YAML file next to the project), applied in order; a
row dropped by an earlier rule keeps that reason. Each rule has a ``reason`` and any of:

* ``before`` / ``after``: ISO time; rows created before / at-or-after it
* ``day``: ``YYYY-MM-DD`` (UTC date of ``created_on``), or a list of days
* ``model``: a model name, or a list
* ``rerun_since``: ISO time; for models with any answer at or after it, drop their earlier rows
  (use a model's latest run, not its trials)
* ``expected: true``: this rule is meant to drop whole runs; don't warn about it

Then each model's first ``first_n`` remaining rows (by time, then ``id_col``) are kept, and
models with fewer than ``min_n`` are left out; kept rows stay in ``df``'s order. :func:`curate` returns the kept rows, a manifest
(per model: kept, first, last, and rows dropped per reason) and warnings: a rule that drops a
batch of ``warn_batch`` or more answers from one model on one day, unless ``expected``. That is
usually a rule written for a trial run catching a real run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import pandas as pd

BEYOND = "beyond first_n"


@dataclass
class Curated:
    data: pd.DataFrame
    manifest: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def _as_list(x) -> list:
    return list(x) if isinstance(x, (list, tuple, set)) else [x]


def _ts(x) -> pd.Timestamp:
    x = pd.Timestamp(x)
    return x.tz_localize("UTC") if x.tzinfo is None else x


def curate(
    df: pd.DataFrame,
    rules: Sequence[Mapping] = (),
    *,
    first_n: int = 100,
    min_n: int | None = None,
    time_col: str = "created_on",
    model_col: str = "model",
    id_col: str = "response_id",
    warn_batch: int = 50,
    beyond_reason: str = BEYOND,
) -> Curated:
    """Apply ``rules`` to ``df`` (one row per answer), keep each model's first ``first_n``.
    ``min_n`` defaults to ``first_n`` (only models with a full set are kept)."""
    min_n = first_n if min_n is None else min_n
    t = pd.to_datetime(df[time_col], format="ISO8601", utc=True)
    day = t.dt.strftime("%Y-%m-%d")
    model = df[model_col]
    why = pd.Series("", index=df.index)
    reasons: list[str] = []
    warnings: list[str] = []
    for r in rules:
        reason = r.get("reason") or f"rule {len(reasons) + 1}"
        if reason not in reasons:
            reasons.append(reason)
        hit = pd.Series(True, index=df.index)
        if "before" in r:
            hit &= t < _ts(r["before"])
        if "after" in r:
            hit &= t >= _ts(r["after"])
        if "day" in r:
            hit &= day.isin([str(x) for x in _as_list(r["day"])])
        if "model" in r:
            hit &= model.isin(_as_list(r["model"]))
        if "rerun_since" in r:
            since = _ts(r["rerun_since"])
            hit &= model.isin(set(model[t >= since])) & (t < since)
        new = hit & (why == "")
        why[new] = reason
        if not r.get("expected"):
            for (m, d), n in df[new].groupby([model[new], day[new]]).size().items():
                if n >= warn_batch:
                    warnings.append(f"rule {reason!r} drops {n} answers from {m} on {d}: a whole run? "
                                    "(set expected: true if that is intended)")
    keep = df[why == ""].assign(_t=t[why == ""]).sort_values(["_t", id_col])
    rank = keep.groupby(model_col).cumcount()
    why[keep.index[rank >= first_n]] = beyond_reason
    n = keep.groupby(model_col).size()
    sel = keep[(rank < first_n) & keep[model_col].isin(n[n >= min_n].index)].drop(columns="_t").sort_index()
    cols = reasons + [beyond_reason]
    man = []
    for m, g in df.assign(_why=why).groupby(model_col):
        s = sel[sel[model_col] == m]
        man.append({model_col: m, "kept": len(s),
                    "first": str(s[time_col].min())[:16] if len(s) else "",
                    "last": str(s[time_col].max())[:16] if len(s) else "",
                    **{c: int((g["_why"] == c).sum()) for c in cols}})
    return Curated(sel, pd.DataFrame(man), warnings)
