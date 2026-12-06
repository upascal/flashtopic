"""Small report helpers for keyword shares: group ordering, pooled shares with bootstrap
CIs, and a plotly heatmap.

plotly (and kaleido, for PNG) are optional: ``pip install flashtopic[report]``. kaleido drives
a headless Chrome, which sometimes fails to start; :func:`write_figure` retries, and falls back
to HTML. If PNG export keeps failing in a long-lived process, a fresh process usually works.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

# Size words in model names, smallest first (rank 3 = no size word = the full model).
DEFAULT_SIZES = (("nano", 0), ("mini", 1), ("flash-lite", 1), ("lite", 1), ("haiku", 1), ("flash", 2),
                 ("sonnet", 2), ("pro", 4), ("opus", 4), ("ultra", 4))


def order_groups(
    names: Sequence[str],
    *,
    families: Sequence[tuple[str, str]] | None = None,
    sizes: Sequence[tuple[str, int]] = DEFAULT_SIZES,
) -> list[str]:
    """Order model names by family → version number → size.

    ``families`` is ``[(name prefix, family), ...]`` in display order; default the first word
    of the name, alphabetically. Unknown prefixes go last.
    """
    fam_of = (lambda m: next((f for p, f in families if m.startswith(p)), "~")) if families else (
        lambda m: m.split()[0] if m.split() else m)
    fam_rank = {f: i for i, f in enumerate(dict.fromkeys(f for _, f in families))} if families else {}

    def number(m: str) -> float:
        x = re.search(r"(\d+(?:\.\d+)?)", m)
        return float(x.group(1)) if x else 0.0

    def size(m: str) -> int:
        return next((r for w, r in sizes if w in m.lower()), 3)

    return sorted(names, key=lambda m: (fam_rank.get(fam_of(m), len(fam_rank)), fam_of(m), number(m), size(m), m))


def family_spans(order: Sequence[str], family_of) -> list[tuple[str, int, int]]:
    """``[(family, first index, last index)]`` runs in an ordered list."""
    spans: list[list] = []
    for i, m in enumerate(order):
        f = family_of(m)
        if spans and spans[-1][0] == f:
            spans[-1][2] = i
        else:
            spans.append([f, i, i])
    return [tuple(s) for s in spans]


def pooled_shares(
    matrix: pd.DataFrame,
    groups: Mapping,
    pools: Mapping[str, Sequence[str]],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, dict]:
    """Share of each label in each pool, each group in the pool weighted equally (so a group
    with 100 docs doesn't swamp one with 10), with a bootstrap CI that resamples documents
    within each group. Returns (long table: pool, key, n, share, lo, hi; {pool: (B, k) replicates})
    — pass two pools' replicates to :func:`pool_change`."""
    rng = np.random.default_rng(seed)
    g = np.array([groups.get(d, "") for d in matrix.index])
    X = matrix.to_numpy(float)
    rows, reps_of = [], {}
    for pname, members in pools.items():
        cells = [X[g == m] for m in members if (g == m).any()]
        if not cells:
            continue
        est = np.mean([c.mean(0) for c in cells], 0)
        reps = np.zeros((n_boot, X.shape[1]))
        for c in cells:
            idx = rng.integers(0, len(c), size=(n_boot, len(c)))
            reps += c[idx].mean(1)
        reps /= len(cells)
        reps_of[pname] = reps
        lo, hi = np.percentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
        for j, k in enumerate(matrix.columns):
            rows.append({"pool": pname, "key": k, "n": int(sum(len(c) for c in cells)),
                         "share": round(float(est[j]), 4), "lo": round(float(lo[j]), 4), "hi": round(float(hi[j]), 4)})
    return pd.DataFrame(rows), reps_of


def pool_change(table: pd.DataFrame, reps: dict, first: str, last: str, *, alpha: float = 0.05) -> pd.DataFrame:
    """Change in share from pool ``first`` to ``last`` with a bootstrap CI and ``clear`` =
    the interval misses 0. With many labels some will miss 0 by chance: a screen, not a test."""
    a = table[table["pool"] == first].set_index("key")["share"]
    b = table[table["pool"] == last].set_index("key")["share"]
    d = reps[last] - reps[first]
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    out = pd.DataFrame({"key": a.index, "share_first": a.values, "share_last": b.reindex(a.index).values,
                        "change": (b.reindex(a.index) - a).round(4).values, "lo": lo.round(4), "hi": hi.round(4)})
    out["clear"] = (out["lo"] > 0) | (out["hi"] < 0)
    return out


def heatmap(
    long: pd.DataFrame,
    table: str,
    order: Sequence[str],
    *,
    min_any: float = 0.05,
    family_of=None,
    total: bool = True,
    title: str | None = None,
):
    """Plotly heatmap of one table from :func:`flashtopic.vocab.match.shares`: columns are the
    groups in ``order`` (+ a Total column, the mean over groups), rows the labels some group
    names in ≥ ``min_any`` of its docs, most named first. Family separators when ``family_of``
    is given. Returns the figure (``None`` when no label qualifies)."""
    import plotly.graph_objects as go

    df = long[(long["table"] == table) & (long["group"].isin(order))]
    share = {(r.group, r.label): float(r.share) for r in df.itertuples()}
    labels = [lab for lab in dict.fromkeys(df["label"]) if max(share.get((m, lab), 0.0) for m in order) >= min_any]
    labels.sort(key=lambda lab: -sum(share.get((m, lab), 0.0) for m in order))
    if not labels:
        return None
    z = [[100 * share.get((m, lab), 0.0) for m in order] for lab in labels]
    cols = list(order)
    if total:
        z = [row + [sum(row) / len(row)] for row in z]
        cols = cols + ["<b>Total (mean of groups)</b>"]
    fig = go.Figure(go.Heatmap(
        z=z, x=list(range(len(cols))), y=labels, zmin=0, zmax=100, colorscale="Blues",
        text=[[f"{v:.1f}" if (total and j == len(order)) else f"{v:.0f}" for j, v in enumerate(row)] for row in z],
        texttemplate="%{text}", textfont=dict(size=11), xgap=2, ygap=2,
        colorbar=dict(title=dict(text="Share of<br>documents (%)"), ticksuffix="%", len=0.6),
        hovertemplate="%{y}<br>%{x}: %{z:.0f}%<extra></extra>"))
    if total:
        fig.add_vline(x=len(order) - 0.5, line=dict(color="#333", width=3))
    if family_of is not None:
        for k, (fam, a, b) in enumerate(family_spans(order, family_of)):
            fig.add_annotation(x=(a + b) / 2, y=-0.55, text=f"<b>{fam}</b>", showarrow=False, yanchor="bottom",
                               font=dict(size=14))
            if k:
                fig.add_vline(x=a - 0.5, line=dict(color="#333", width=1.5))
    fig.update_xaxes(tickvals=list(range(len(cols))), ticktext=cols, tickangle=-45, showgrid=False)
    fig.update_yaxes(autorange="reversed", title_text=table, showgrid=False)
    fig.update_layout(title=dict(text=title or f"{table}, by group", x=0.01), template="plotly_white",
                      font=dict(family="Helvetica, Arial, sans-serif", size=13),
                      width=max(900, 160 + 62 * len(cols) + 260), height=200 + 34 * len(labels) + 120,
                      margin=dict(l=250, r=40, t=100, b=150))
    return fig


def write_figure(fig, path: str | Path, *, scale: int = 2, attempts: int = 4) -> Path:
    """Write PNG via kaleido with retries; on failure write ``.html`` next to it instead."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    for i in range(attempts):
        try:
            fig.write_image(p, scale=scale)
            return p
        except Exception:  # noqa: BLE001 — kaleido/Chrome start-up failures are varied
            if i < attempts - 1:
                time.sleep(2)
    html = p.with_suffix(".html")
    fig.write_html(html)
    return html


# --------------------------------------------------------------------------- #
# Static SVG heatmap (no plotly): items as rows, groups as columns
# --------------------------------------------------------------------------- #
SVG_PALETTE = ("#4C78A8", "#E45756", "#54A24B", "#9D6FB0", "#B279A2", "#72B7B2")


def _heat(v: float) -> str:
    a = 1 - v
    return f"rgb({int(255 * a + 25 * (1 - a))},{int(255 * a + 70 * (1 - a))},{int(255 * a + 140 * (1 - a))})"


def heatmap_svg(
    tables: pd.DataFrame,
    parts: Sequence[tuple[str, str | None]],
    *,
    title: str,
    subtitle: str = "",
    families: Sequence[tuple[str, str]] = (),
) -> str:
    """An SVG heatmap from a ``kw_tables.csv``-style frame (columns table, label, group, share;
    group ``"All"`` = pooled). ``parts``: ``[(table, row-group heading or None)]``, joined top to
    bottom, each ordered by pooled share. Columns: All, then the groups in the frame's order;
    a group's name is coloured by the first ``families`` prefix it starts with."""
    import html

    groups = ["All"] + [g for g in dict.fromkeys(tables.group) if g != "All"]
    color_of = {p: SVG_PALETTE[i % len(SVG_PALETTE)] for i, (p, _) in enumerate(families)}
    fam = lambda g: next((c for p, c in color_of.items() if g.startswith(p)), "#222")
    rows = []  # ("head", text) or ("item", table, label)
    for tb, head in parts:
        t = tables[tables.table == tb]
        if head:
            rows.append(("head", head))
        rows += [("item", tb, lab) for lab in t[t.group == "All"].sort_values("share", ascending=False).label]
    L, top, cw, ch = 260, 175, 30, 18
    W = L + len(groups) * cw + 30
    H = top + sum(ch + (6 if r[0] == "head" else 0) for r in rows) + 20
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Helvetica,Arial,sans-serif" font-size="11">',
         '<rect width="100%" height="100%" fill="white"/>',
         f'<text x="10" y="20" font-size="15" font-weight="bold">{html.escape(title)}</text>',
         f'<text x="10" y="38" fill="#555" font-size="12">{html.escape(subtitle, quote=False)}</text>']
    for j, g in enumerate(groups):
        x = L + j * cw + (8 if j else 0) + cw / 2 + 3
        o.append(f'<text transform="translate({x},{top - 6}) rotate(-60)" font-size="11" fill="{fam(g)}" '
                 f'font-weight="{"bold" if g == "All" else "normal"}">{html.escape(g)}</text>')
    share = tables.set_index(["table", "label", "group"])["share"]
    y = top
    for r in rows:
        if r[0] == "head":
            y += 6
            o.append(f'<text x="10" y="{y + 13}" font-weight="bold" font-size="12">{html.escape(r[1])}</text>')
            o.append(f'<line x1="10" y1="{y + 16}" x2="{W - 20}" y2="{y + 16}" stroke="#999"/>')
            y += ch
            continue
        _, tb, lab = r
        o.append(f'<text x="{L - 8}" y="{y + 13}" text-anchor="end">{html.escape(lab)}</text>')
        for j, g in enumerate(groups):
            v = float(share.get((tb, lab, g), 0.0))
            x = L + j * cw + (8 if j else 0)
            o += [f'<rect x="{x}" y="{y}" width="{cw - 2}" height="{ch - 2}" fill="{_heat(v)}"/>',
                  f'<text x="{x + cw / 2 - 1}" y="{y + 12.5}" text-anchor="middle" font-size="9.5" '
                  f'fill="{"white" if v > 0.55 else "#333"}">{round(v * 100)}</text>']
        y += ch
    o.append("</svg>")
    return "\n".join(o)
