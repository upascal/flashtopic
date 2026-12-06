"""Keyword hits as cheap per-document labels for :mod:`flashtopic.prevalence`.

A regex hit is a surrogate ``f``: free on every document, but it misses paraphrases and fires
on the wrong sense. The prevalence estimators are unbiased for *any* surrogate, so a small
probability-sampled gold set (a human or an LLM judge reading the document for the
*construct*, not the keyword) turns raw keyword shares into debiased shares with CIs:

1. ``f = keyword_surrogate(matrix, key)`` — the 0/1 column, over the whole corpus.
2. ``design = keyword_design(f, score=...)`` — label (most of) the hits, and a sample of
   the non-hits split by a score so that near-misses (documents that hit related labels)
   are oversampled; every sampled doc carries its inclusion probability and stratum.
3. Gold labels ``y`` for ``design.doc_ids`` (positions in ``matrix``), from
   :func:`flashtopic.prevalence.run_judge` with a codebook, or a human.
4. ``keyword_prevalence(key, f, design, y, groups=...)`` — PPI estimate + CI for the corpus
   and for each group (domain estimates from the same gold set).

To feed several keyword columns into the cross-fitted surrogate regression instead (when a
single regex is a weak ``f``), :func:`keyword_features` returns a
:class:`~flashtopic.prevalence.features.FeatureMatrix` to ``hstack`` with the other blocks.

Positions, not doc ids: ``design.doc_ids`` index the rows of ``matrix``; map back with
``matrix.index[design.doc_ids]``.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from flashtopic.prevalence.estimate import (
    MIN_CELL,
    PrevalenceResult,
    estimate_prevalence,
    ppi_analytic_ci,
    ppi_point,
    weighted_confusion_rates,
)
from flashtopic.prevalence.features import FeatureMatrix
from flashtopic.prevalence.prototypes import TopicSurrogate
from flashtopic.prevalence.sampling import SampleDesign, design_sample


def keyword_surrogate(matrix: pd.DataFrame, key: str) -> np.ndarray:
    """The 0/1 hit column for ``"table: label"`` as an int array (row order of ``matrix``)."""
    return matrix[key].to_numpy().astype(int)


def related_score(matrix: pd.DataFrame, key: str) -> np.ndarray:
    """Default near-miss score: hits on the *other* labels of the same table."""
    table = key.split(": ", 1)[0]
    cols = [c for c in matrix.columns if c.startswith(table + ": ") and c != key]
    return matrix[cols].sum(axis=1).to_numpy().astype(float) if cols else np.zeros(len(matrix))


def keyword_design(
    f_pop: np.ndarray,
    *,
    score: np.ndarray | None = None,
    n_pos: int = 60,
    neg_bin_alloc: tuple[int, ...] = (40, 20),
    seed: int = 0,
    label: str = "keyword",
) -> SampleDesign:
    """Stratified gold design: hits (stratum 0) and non-hits split into score bins, highest
    score first (strata 1..k). Same rules as :func:`flashtopic.prevalence.design_sample`."""
    f = np.asarray(f_pop).astype(bool)
    s = np.zeros(len(f)) if score is None else np.asarray(score, float)
    # tiny jitter so equal scores split into equal-count bins in a seeded order
    s = s + np.random.default_rng(seed).uniform(0, 1e-6, len(s))
    sur = TopicSurrogate(topic_id=label, prototype=np.zeros(1), f_memb=f, score=s, naive=float(f.mean()))
    return design_sample(sur, n_pos=n_pos, neg_bin_alloc=neg_bin_alloc, seed=seed)


def keyword_features(matrix: pd.DataFrame, keys: Sequence[str] | None = None, doc_ids=None) -> FeatureMatrix:
    """Keyword hits as surrogate-regression features (``kw:<table: label>`` columns).

    ``doc_ids`` are positions in ``matrix`` (default all rows)."""
    keys = list(keys or matrix.columns)
    pos = np.arange(len(matrix)) if doc_ids is None else np.asarray(doc_ids, int)
    X = matrix[keys].to_numpy(float)[pos]
    return FeatureMatrix(pos, X, [f"kw:{k}" for k in keys])


def _domain(key, f_pop, design: SampleDesign, y, in_dom_pop, in_dom_gold, alpha=0.05) -> PrevalenceResult:
    """PPI for a domain (a subset of documents) from the corpus-wide design: residuals of gold
    docs outside the domain count as 0, the denominator is the domain's size."""
    n_d = int(in_dom_pop.sum())
    f_s = design.f_s.astype(float)
    y = np.asarray(y, float)
    m = in_dom_gold.astype(float)
    p_hat = float(f_pop[in_dom_pop].mean()) if n_d else float("nan")
    pi = ppi_point(p_hat, f_s * m, y * m, design.pi_s, max(n_d, 1))
    lo, hi, se = ppi_analytic_ci(pi, f_s * m, y * m, design.pi_s, design.strata, max(n_d, 1), alpha=alpha)
    g = in_dom_gold.astype(bool)
    tpr, fpr = weighted_confusion_rates(f_s[g], y[g], 1 / design.pi_s[g]) if g.any() else (np.nan, np.nan)
    cells = [((f_s[g] == a) & (y[g] == b)).sum() for a in (0, 1) for b in (0, 1)]
    return PrevalenceResult(
        topic_id=key, n_docs=n_d, n_gold=int(g.sum()), n_gold_pos=int(y[g].sum()), naive=p_hat,
        tpr=tpr, fpr=fpr, pi_acc=float("nan"), pi_ppi=pi, ci_low=lo, ci_high=hi, se=se,
        ci_method="ppi_analytic_domain", min_cell=int(min(cells)), reliable=bool(min(cells) >= MIN_CELL))


def keyword_prevalence(
    key: str,
    f_pop: np.ndarray,
    design: SampleDesign,
    y: np.ndarray,
    *,
    groups: Sequence | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Debiased share of documents with the construct behind ``key``: one row for ``All`` and,
    with ``groups`` (one value per row of the matrix), one per group. Columns are
    :class:`~flashtopic.prevalence.estimate.PrevalenceResult`'s fields plus ``group``."""
    f_pop = np.asarray(f_pop, float)
    y = np.asarray(y, float)
    whole = estimate_prevalence(key, f_pop, design.f_s, y, design.pi_s, design.strata, alpha=alpha)
    rows = [{"group": "All", **whole.to_dict()}]
    if groups is not None:
        g = np.asarray(groups)
        for name in pd.unique(g):
            r = _domain(key, f_pop, design, y, g == name, g[design.doc_ids] == name, alpha)
            rows.append({"group": name, **r.to_dict()})
    return pd.DataFrame(rows)


def gold_lookup(design: SampleDesign, labels: Mapping[int, int]) -> np.ndarray:
    """``y`` in design order from ``{row position: 0/1}`` (raises if one is missing)."""
    return np.array([int(labels[int(d)]) for d in design.doc_ids])
