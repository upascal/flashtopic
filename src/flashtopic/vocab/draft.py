"""Merge the sweep's spellings into names and draft a regex per name, for a human to edit.

1. :func:`merge_spellings` — within each sweep category, link spellings that share a fold key
   (case / diacritics / punctuation), that the LLM gave the same canonical name, or that
   :func:`flashtopic.corpus.aliases.build_alias_map` merges (acronym ↔ expansion, person-name suffix,
   close spelling variants). Each cluster gets the name with the most documents.
2. :func:`draft_regex` — one case-insensitive pattern covering a name's spellings: words
   joined by any space or dash, diacritics as character classes (``[sş]``), optional
   apostrophes, ``s?`` where both singular and plural were seen, short all-caps acronyms
   matched case-sensitively, and spellings already caught by a shorter pattern dropped.
3. :func:`draft_vocabulary` — a :class:`~flashtopic.vocab.vocabulary.Vocabulary` with one label
   per name in at least ``min_docs`` documents, each with a note listing what it was drafted
   from. It is a starting point: read it, merge and split labels, widen or tighten patterns.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Mapping

import pandas as pd

from flashtopic.corpus.aliases import EntityStats, _UnionFind, build_alias_map
from flashtopic.vocab.sweep import fold
from flashtopic.vocab.vocabulary import Table, Vocabulary

SEP = r"[\s\-\u2011\u2013]+"  # space, hyphen, non-breaking hyphen or en dash (ASCII-only pattern text)
# sweep category → entity type for alias merging (acronyms for ORG/EVENT/GPE-LOC, surname suffixes
# for PERSON); a project with its own categories passes ``alias_labels`` for them
_ALIAS_LABEL = {"person": "PERSON", "organization": "ORG", "event": "EVENT", "place": "GPE", "site": "LOC",
                "group": "NORP"}


# --------------------------------------------------------------------------- #
# 1. merge spellings
# --------------------------------------------------------------------------- #
def merge_spellings(vocab: pd.DataFrame, *, use_aliases: bool = True,
                    alias_labels: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Add a ``name`` column (the merged canonical name) to a sweep vocabulary table
    (:func:`flashtopic.vocab.sweep.compile_vocab`). ``alias_labels`` maps extra sweep categories
    to an entity type (PERSON, ORG, EVENT, GPE, LOC, NORP) for alias merging."""
    labels = {**_ALIAS_LABEL, **(alias_labels or {})}
    out = vocab.copy()
    out["name"] = ""
    for cat, block in vocab.groupby("category", sort=False):
        uf = _UnionFind()
        # each spelling (by fold key) joins its majority canonical name
        can_docs: dict = defaultdict(Counter)
        for r in block.itertuples():
            can_docs[fold(r.surface)][fold(r.canonical)] += int(r.n_docs)
        for f, cans in can_docs.items():
            uf.find(f)
            top = cans.most_common(1)[0][0]
            if top:
                uf.union(f, top)
        if use_aliases:
            stats: dict[str, EntityStats] = {}
            for r in block.itertuples():
                st = stats.setdefault(fold(r.surface), EntityStats())
                st.df += int(r.n_docs)
                st.surfaces[r.surface] += int(r.n_docs)
                st.labels[labels.get(cat, str(cat).upper())] += 1
            for a, b in build_alias_map({k: v for k, v in stats.items() if k}).items():
                uf.union(a, b)
        # name each cluster by the canonical with the most docs
        votes: dict = defaultdict(Counter)
        for r in block.itertuples():
            votes[uf.find(fold(r.surface))][r.canonical] += int(r.n_docs)
        names = {root: c.most_common(1)[0][0] for root, c in votes.items()}
        out.loc[block.index, "name"] = [names[uf.find(fold(s))] for s in block["surface"]]
    return out


def name_table(merged: pd.DataFrame, mentions: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (category, name): n_docs (exact from ``mentions`` when given, else the sum
    over spellings, an upper bound), roles, and the spellings by doc count."""
    rows = []
    surf_name = {(r.category, r.surface): r.name for r in merged.itertuples()}
    exact: dict = {}
    if mentions is not None and not mentions.empty:
        m = mentions.assign(name=[surf_name.get((c, s), "") for c, s in zip(mentions["category"], mentions["surface"])])
        exact = m.groupby(["category", "name"])["doc_id"].nunique().to_dict()
    for (cat, name), g in merged.groupby(["category", "name"], sort=False):
        g = g.sort_values("n_docs", ascending=False)
        roles = sorted({x for rs in g["roles"].fillna("") for x in str(rs).split("/") if x})
        rows.append({"category": cat, "name": name,
                     "n_docs": int(exact.get((cat, name), g["n_docs"].sum())),
                     "roles": "/".join(roles), "spellings": list(g["surface"])})
    return pd.DataFrame(rows).sort_values(["category", "n_docs"], ascending=[True, False]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 2. draft a regex
# --------------------------------------------------------------------------- #
def _char(ch: str) -> str:
    if ch in "'’`":
        return "['’]?"
    base = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
    low = ch.lower()
    if len(low) != 1:  # "İ".lower() is "i" + a combining dot
        low = base.lower() or low
    if base and base.lower() != low:
        return f"[{re.escape(base.lower())}{re.escape(low)}]"
    if low == "ı":  # dotless i (Turkish) ↔ i
        return "[iı]"
    return re.escape(low)


def _spelling_pattern(s: str) -> str:
    s = re.sub(r"[*#_`]+", "", s).strip().strip(".,;:")
    toks = [t for t in re.split(r"[\s\-‑–/]+", s) if t]
    if not toks:
        return ""
    if len(toks) == 1 and toks[0].isupper() and toks[0].isalpha() and len(toks[0]) <= 5:
        return rf"\b(?-i:{re.escape(toks[0])})\b"  # short acronym: case-sensitive
    body = SEP.join("".join(_char(c) for c in t) for t in toks)
    lead = r"\b" if re.match(r"\w", toks[0][0]) else ""
    tail = r"\b" if re.match(r"\w", toks[-1][-1]) else ""
    return lead + body + tail


def draft_regex(spellings) -> str:
    """One pattern for a list of spellings (see module docs). Returns '' for no spellings."""
    pats: dict[str, str] = {}
    for s in spellings:
        p = _spelling_pattern(str(s))
        if p:
            pats.setdefault(p, str(s))
    # singular + plural seen → one pattern with s?
    for p in list(pats):
        if p.endswith(r"s\b") and p[:-3] + r"\b" in pats:
            pats.pop(p)
            single = p[:-3] + r"\b"
            pats[p[:-3] + r"s?\b"] = pats.pop(single)
    # drop a pattern whose spelling a shorter kept pattern already finds
    kept: list[str] = []
    for p in sorted(pats, key=lambda x: (len(x), x)):
        if not any(re.search(k, pats[p], re.I) for k in kept):
            kept.append(p)
    return "|".join(kept)


# --------------------------------------------------------------------------- #
# 3. draft a vocabulary
# --------------------------------------------------------------------------- #
def _covers(row, spec: str) -> bool:
    cat, _, role = spec.partition(":")
    return row["category"] == cat and (not role or role in str(row.get("roles", "")).split("/"))


def draft_vocabulary(
    merged: pd.DataFrame,
    *,
    tables: Mapping[str, list[str]] | None = None,
    mentions: pd.DataFrame | None = None,
    min_docs: int = 3,
    max_labels: int | None = None,
) -> Vocabulary:
    """Draft a vocabulary from :func:`merge_spellings` output.

    ``tables`` maps a table name to the sweep categories it covers (``group:<role>`` = groups
    with that role); default one table per category. Names below ``min_docs`` docs are left
    out; ``max_labels`` caps each table (most-used names first).
    """
    names = name_table(merged, mentions)
    tables = dict(tables or {str(c).replace("_", " ").title(): [c] for c in names["category"].unique()})
    v = Vocabulary()
    for tname, specs in tables.items():
        v.tables.setdefault(tname, Table(tname, covers=list(specs)))
        rows = [r for r in names.to_dict("records") if r["n_docs"] >= min_docs and any(_covers(r, s) for s in specs)]
        rows.sort(key=lambda r: -r["n_docs"])
        for r in rows[:max_labels] if max_labels else rows:
            rx = draft_regex(r["spellings"])
            if not rx or r["name"] in v.tables[tname].labels:
                continue
            note = f"drafted from {r['n_docs']} docs; spellings: " + "; ".join(r["spellings"][:12])
            v.add(tname, r["name"], rx, note=note)
    return v.compile()


# --------------------------------------------------------------------------- #
# 4. labels from tagged n-grams (figures, framing moves, key terms)
# --------------------------------------------------------------------------- #
NUM_GUARD = r"(?<![\d.,])"  # so "1.5 million" is not read as "5 million"
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
PHRASE_TABLES = {"number": "Figures", "framing": "Framing", "term": "Terms"}


def _number_pattern(num: str) -> str:
    """``600,000`` → ``600,?000``; ``1.5`` → ``1\\.5``; guarded so it is not part of a longer number."""
    body = re.escape(num).replace(",", ",?")
    return NUM_GUARD + body + r"(?![\d]|,\d)"


def _plural(w: str) -> str:
    if re.search(r"[^aeiou]y$", w):
        return w[:-1] + "ies"
    return w + ("es" if re.search(r"(s|x|z|ch|sh)$", w) else "s")


def _number_forms(phrase: str) -> list[str]:
    """The phrase, its last word in the other number (camp/camps, chambers/chamber), and its first
    word made plural (crime against humanity / crimes against humanity). Words of 3+ letters only."""
    words = phrase.split()
    if not words or _NUMBER.search(phrase):
        return [phrase]
    out = [phrase]
    last = words[-1]
    if re.fullmatch(r"[A-Za-z\u00C0-\u024F]{3,}", last):
        if re.search(r"ies$", last, re.I):
            out.append(" ".join(words[:-1] + [last[:-3] + "y"]))
        elif re.search(r"[^s]s$", last, re.I):
            out.append(" ".join(words[:-1] + [last[:-1]]))
        else:
            out.append(" ".join(words[:-1] + [_plural(last)]))
    first = words[0]
    if len(words) > 2 and re.fullmatch(r"[a-z\u00C0-\u024F]{4,}", first) and not first.endswith("s"):
        out.append(" ".join([_plural(first)] + words[1:]))
    return list(dict.fromkeys(out))


def phrase_regex(phrase: str) -> str:
    """One pattern for an n-gram: numbers guarded against longer numbers (thousands commas
    optional), words as in :func:`draft_regex` (any space or dash, diacritic classes). A phrase of
    words also matches its last word in the other number and, for three words or more, its first
    word plural (``extermination camp`` matches ``extermination camps``; ``crime against
    humanity`` matches ``crimes against humanity``)."""
    phrase = re.sub(r"[*#_`]+", "", phrase).strip().strip(".,;:")
    forms = _number_forms(phrase)
    if len(forms) > 1:
        return "|".join(dict.fromkeys(_phrase_regex_one(f) for f in forms if _phrase_regex_one(f)))
    return _phrase_regex_one(phrase)


def _phrase_regex_one(phrase: str) -> str:
    parts: list[str] = []
    pos = 0
    for m in _NUMBER.finditer(phrase):
        words = phrase[pos:m.start()].strip()
        if words:
            parts.append(_spelling_pattern(words).removesuffix(r"\b"))
        parts.append(_number_pattern(m.group()))
        pos = m.end()
    rest = phrase[pos:].strip()
    if rest:
        p = _spelling_pattern(rest)
        parts.append(p.removeprefix(r"\b") if parts else p)
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return SEP.replace("+", "*").join(parts)


# --------------------------------------------------------------------------- #
# figures: one label per number, whatever way it is written
# --------------------------------------------------------------------------- #
_UNITS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
          "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_WORD_NUM = {w: i + 1 for i, w in enumerate(_UNITS)} | {w: 20 + 10 * i for i, w in enumerate(_TENS)}
_SCALE = {"thousand": 10**3, "million": 10**6, "billion": 10**9}
_RANGE_WORDS = {"to", "and", "-", "\u2011", "\u2013", "\u2014"}
RANGE_SEP = r"\s*(?:[\-\u2011\u2013\u2014]|to\b|and\b)\s*"
# a point figure does not count as the end of a range ("6 to 11 million" is not "11 million")
RANGE_END_GUARD = "".join(rf"(?<!{g})" for g in (
    r"\d to ", r"\d-", r"\d\u2013", r"\d\u2014", r"\d - ", r"\d \u2013 ", r"\d and ",
    r"million to ", r"million and ", r"million-", r"million\u2013", r"million \u2013 "))


def _num_words(n: int) -> str | None:
    """1\u201399 as a word pattern (``25`` → ``twenty[\\s\\-]?five``), else None."""
    if 1 <= n < 20:
        return _UNITS[n - 1]
    if 20 <= n < 100:
        tens = _TENS[n // 10 - 2]
        return tens if n % 10 == 0 else tens + r"[\s\-\u2011\u2013]?" + _UNITS[n % 10 - 1]
    return None


def _fmt_num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def figure_key(phrase: str) -> tuple:
    """A figure's canonical form, so different ways of writing it compare equal:
    ``6 million`` = ``six million`` = ``6,000,000`` → (('n', '6'), ('w', 'million'));
    ``11 to 17 million`` = ``11\u201317 million`` = ``11 17 million`` = ``11 million to 17 million``
    → (('n', '11'), ('n', '17'), ('w', 'million'))."""
    s = re.sub(r"[*#_`]+", "", phrase).strip().strip(".,;:").lower()
    toks = re.findall(r"\d[\d,]*(?:\.\d+)?|[a-z']+|[\-\u2011\u2013\u2014]", s)
    out: list = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t[0].isdigit():
            val = float(t.replace(",", ""))
            if val >= 10**6 and val % 10**5 == 0 and not (i + 1 < len(toks) and toks[i + 1] in _SCALE):
                out += [("n", _fmt_num(val / 10**6)), ("w", "million")]
            else:
                out.append(("n", _fmt_num(val)))
        elif t in _WORD_NUM:
            val = _WORD_NUM[t]
            if val >= 20:
                j = i + 2 if i + 2 < len(toks) and toks[i + 1] in _RANGE_WORDS - {"to", "and"} else i + 1
                if j < len(toks) and toks[j] in _UNITS[:9]:
                    i = j
                    val += _WORD_NUM[toks[i]]
            out.append(("n", _fmt_num(val)))
        else:
            out.append(("w", fold(t)) if t not in _RANGE_WORDS else ("r", t))
        i += 1
    # "25 thousand" is 25,000
    merged: list = []
    for k, v in out:
        if k == "w" and v == "thousand" and merged and merged[-1][0] == "n":
            merged[-1] = ("n", _fmt_num(float(merged[-1][1]) * 1000))
        else:
            merged.append((k, v))
    out = merged
    # connectors count only between two numbers; a unit repeated inside a range is dropped
    # ("17 million to 20" is read as 17 to 20 million)
    key: list = []
    carry = None
    for j, (k, v) in enumerate(out):
        if k == "r":
            continue
        if k == "w" and v in _SCALE and j + 2 < len(out) and out[j + 1][0] == "r" and out[j + 2][0] == "n":
            if v not in {w for kk, w in out[j + 2:] if kk == "w"}:
                carry = v
            continue
        key.append((k, v))
        if carry and k == "n" and not (j + 1 < len(out) and out[j + 1][0] in "nr"):
            key.append(("w", carry))
            carry = None
    return tuple(key)


def _digits(x: float) -> str:
    """A number for a label name: thousands commas, except a whole number 1000\u20132099, which is
    more often a year (``1941``, not ``1,941``). Matching is unaffected: commas are optional there."""
    if float(x).is_integer() and 1000 <= x < 2100:
        return str(int(x))
    return f"{x:,.10f}".rstrip("0").rstrip(".")


def figure_name(key: tuple) -> str:
    """A readable name for a :func:`figure_key`: ``(11, 17, million)`` → ``11 to 17 million``."""
    out: list[str] = []
    for j, (k, v) in enumerate(key):
        if k == "n":
            x = float(v)
            out.append(_digits(x) if x >= 1000 else v)
            if j + 1 < len(key) and key[j + 1][0] == "n":
                out.append("to")
        else:
            out.append(v)
    return " ".join(out)


def _num_pattern(v: str, scale: str | None) -> str:
    """One number in all its spellings: digits (thousands commas optional), the word for 1\u201399,
    and with a ``million`` / ``billion`` / ``thousand`` after it also the number written out in full."""
    x = float(v)
    digits = f"{x:,.10f}".rstrip("0").rstrip(".")  # comma optional below: "1,941" also matches "1941"
    alts = [re.escape(digits).replace(",", ",?") + r"(?![\d]|,\d)"]
    if x.is_integer() and _num_words(int(x)):
        alts.append(r"\b" + _num_words(int(x)) + r"\b")
    if not scale and x >= 1000 and x % 1000 == 0 and x < 10**6:
        k = int(x // 1000)
        kw = _num_words(k)
        kalt = str(k) + (f"|{kw}" if kw else "")
        alts.append(rf"(?:{kalt})[\s\-\u2011\u2013]*thousand\b")
    body = "(?:" + "|".join(alts) + ")" if len(alts) > 1 else alts[0]
    if scale:
        body += r"[\s\-\u2011\u2013]*" + scale + r"s?\b"
        full = x * _SCALE[scale]
        if full.is_integer():
            whole = re.escape(f"{int(full):,}").replace(",", ",?") + r"(?![\d]|,\d)"
            body = f"(?:{body}|{whole})"
    return body


def figure_regex(phrase: str) -> str:
    """A pattern for a figure from its :func:`figure_key`: every spelling of each number
    (``6 million`` also matches ``six million`` and ``6,000,000``), a range with any connector
    (``11 to 17 million`` matches ``11\u201317 million``, ``11 million to 17 million``, ``between 11 and
    17 million``), and a figure that starts with a number is not counted as the end of a range."""
    key = figure_key(phrase)
    if not key:
        return ""
    parts: list[str] = []
    i = 0
    while i < len(key):
        k, v = key[i]
        if k != "n":
            parts.append((SEP if parts else r"\b") + re.escape(v).replace(r"\ ", SEP) + r"\b")
            i += 1
            continue
        run = [v]
        while i + len(run) < len(key) and key[i + len(run)][0] == "n":
            run.append(key[i + len(run)][1])
        nxt = i + len(run)
        scale = key[nxt][1] if nxt < len(key) and key[nxt][1] in _SCALE else None
        pats = [_num_pattern(n, None) for n in run[:-1]]
        if scale:
            pats = [p + rf"(?:[\s\-\u2011\u2013]*{scale}s?\b)?" for p in pats]
        pats.append(_num_pattern(run[-1], scale))
        lead = (SEP.replace("+", "*") if parts else NUM_GUARD + RANGE_END_GUARD)
        parts.append(lead + RANGE_SEP.join(pats))
        i = nxt + (1 if scale else 0)
    return "".join(parts)


def draft_phrase_labels(
    tags: pd.DataFrame,
    *,
    vocab: Vocabulary | None = None,
    categories: Mapping[str, str] | None = None,
    keywords: tuple[str, ...] = ("yes",),
    min_docs: int = 3,
) -> Vocabulary:
    """Add labels for tagged n-grams (:func:`flashtopic.vocab.tag.tag_ngrams` output) whose
    ``llm_category`` is a key of ``categories`` (default number → Figures, framing → Framing,
    term → Terms) and whose ``keyword`` tag is in ``keywords``. Phrases an existing label in
    ``vocab`` already matches are skipped. Returns ``vocab`` (or a new vocabulary) with them added.
    """
    cats = dict(categories or PHRASE_TABLES)
    v = vocab if vocab is not None else Vocabulary()
    have = [lab.pattern for lab in v.labels()]
    rows = tags[tags["llm_category"].isin(list(cats)) & tags["keyword"].isin(list(keywords))
                & (tags["n_docs"] >= min_docs)].sort_values("n_docs", ascending=False)
    for r in rows.to_dict("records"):
        phrase = str(r["ngram"])
        if any(p.search(phrase) for p in have):
            continue
        rx = phrase_regex(phrase)
        if not rx:
            continue
        table = cats[r["llm_category"]]
        if table not in v.tables:
            v.tables[table] = Table(table)
        if phrase in v.tables[table].labels:
            continue
        lab = v.add(table, phrase, rx, note=f"from tagged n-gram in {int(r['n_docs'])} docs: {r.get('reason', '')}".strip())
        have.append(lab.pattern)
    return v.compile()
