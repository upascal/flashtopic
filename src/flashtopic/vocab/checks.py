"""Cheap checks on a vocabulary, no gold labels needed: look at matches, look around them, lint.

These are the checks that made a hand-reviewed vocabulary better than a one-pass one:

* :func:`label_examples` — a few matches per label with their context, plus (``misses``) docs
  that a related cue finds but the label does not — read them before trusting a label.
* :func:`context_words` — the words that most often sit next to a pattern's matches (e.g.
  "inventor" next to "Italian" in 106 of 111 docs → split "Italian inventor" from "inventor (any)").
* :func:`lint_vocabulary` — labels that never match, match nearly every doc (they don't
  separate groups; compare the first sentence instead), have one alternative doing most of
  the matching on a generic word, or duplicate another label's hits. It also flags patterns
  that match inside longer words, lack a word boundary, span clauses, count the end of a
  range as a figure, or miss sentences that hold all of an alternative's words.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from typing import Mapping, Sequence

import pandas as pd

from flashtopic.vocab.match import first_sentence, match_matrix
from flashtopic.vocab.ngrams import STOP
from flashtopic.vocab.vocabulary import Label, Vocabulary

_WORD = re.compile(r"[^\W\d_][\w'’\-]*")


def _scope_text(lab: Label, text: str) -> str:
    return first_sentence(text) if lab.scope == "first_sentence" else text


def _snippet(text: str, a: int, b: int, width: int) -> str:
    s, e = max(0, a - width), min(len(text), b + width)
    out = text[s:a] + "«" + text[a:b] + "»" + text[b:e]
    return ("…" if s else "") + re.sub(r"\s+", " ", out).strip() + ("…" if e < len(text) else "")


def label_examples(
    texts: Mapping,
    vocab: Vocabulary,
    *,
    k: int = 3,
    width: int = 70,
    labels: list[str] | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Up to ``k`` random matching docs per label: label, doc_id, snippet (match in «»)."""
    rng = random.Random(seed)
    ids = list(texts)
    rows = []
    for lab in vocab.labels():
        if labels and lab.key not in labels:
            continue
        hits = []
        for d in ids:
            t = _scope_text(lab, texts[d])
            m = lab.search(t)
            if m:
                hits.append((d, t, m))
        for d, t, m in rng.sample(hits, min(k, len(hits))):
            rows.append({"label": lab.key, "doc_id": d, "snippet": _snippet(t, m.start(), m.end(), width)})
    return pd.DataFrame(rows, columns=["label", "doc_id", "snippet"])


def misses(texts: Mapping, vocab: Vocabulary, label: str, cue: str, *, k: int = 5, width: int = 70,
           seed: int = 0) -> pd.DataFrame:
    """Docs where the regex ``cue`` matches but ``label`` does not (e.g. cue ``lemkin`` for a
    label drafted as ``raphael lemkin``): doc_id, snippet around the cue. Reading these shows
    whether the label is too narrow."""
    lab = vocab[label]
    rx = re.compile(cue, re.I)
    rows = []
    for d, text in texts.items():
        t = _scope_text(lab, text)
        m = rx.search(t)
        if m and not lab.search(t):
            rows.append({"doc_id": d, "snippet": _snippet(t, m.start(), m.end(), width)})
    random.Random(seed).shuffle(rows)
    return pd.DataFrame(rows[:k], columns=["doc_id", "snippet"])


def context_words(
    texts: Mapping,
    regex: str,
    *,
    window: int = 5,
    top: int = 15,
    stop: frozenset = STOP,
) -> pd.DataFrame:
    """Words within ``window`` words of a match, by the number of docs they co-occur in:
    word, n_docs, share (of docs with a match)."""
    rx = re.compile(regex, re.I)
    counts: Counter = Counter()
    n = 0
    for text in texts.values():
        seen: set = set()
        found = False
        for m in rx.finditer(text):
            found = True
            left = _WORD.findall(text[max(0, m.start() - 12 * window):m.start()])[-window:]
            right = _WORD.findall(text[m.end():m.end() + 12 * window])[:window]
            seen.update(w.lower() for w in left + right if w.lower() not in stop and len(w) > 2)
        if found:
            n += 1
            counts.update(seen)
    rows = [{"word": w, "n_docs": c, "share": round(c / n, 3)} for w, c in counts.most_common(top)]
    return pd.DataFrame(rows, columns=["word", "n_docs", "share"])


def alternatives(regex: str) -> list[str]:
    """Top-level ``|`` alternatives of a pattern (respecting groups and classes)."""
    out, depth, cls, cur, i = [], 0, False, "", 0
    while i < len(regex):
        c = regex[i]
        if c == "\\" and i + 1 < len(regex):
            cur += regex[i:i + 2]
            i += 2
            continue
        if cls:
            cls = c != "]"
        elif c == "[":
            cls = True
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == "|" and depth == 0:
            out.append(cur)
            cur = ""
            i += 1
            continue
        cur += c
        i += 1
    out.append(cur)
    return [a for a in out if a]


def _is_bare_word(alt: str) -> bool:
    core = re.sub(r"\\b|\(\?-i:|\)|s\?$", "", alt)
    return bool(re.fullmatch(r"[a-z]+", core))


def lint_vocabulary(
    texts: Mapping,
    vocab: Vocabulary,
    *,
    matrix: pd.DataFrame | None = None,
    universal: float = 0.95,
    broad: float = 0.6,
    duplicate: float = 0.95,
    inside: float = 0.05,
    window: int = 20,
    crossing: float = 0.2,
    range_share: float = 0.05,
    undercount: float = 0.1,
    audit: bool = True,
    stance_tables: Sequence[str] = (),
) -> pd.DataFrame:
    """Warnings, one row each: label, kind, detail.

    * ``no_hits`` — matches no doc.
    * ``near_universal`` — matches ≥ ``universal`` of docs: it cannot separate groups.
    * ``broad_word`` — one bare-word alternative (no spaces, e.g. ``\\barmy\\b``) makes ≥
      ``broad`` of the label's hits: probably catching more than the label means.
    * ``duplicate`` — hits overlap another label in the same table at Jaccard ≥ ``duplicate``:
      merge them, or keep both on purpose.

    With ``audit`` (default), also these checks on how the pattern matches:

    * ``inside_word`` — ≥ ``inside`` of the matches cut into a longer word: they start mid-word
      ("ally" in "officially"), or end mid-word where the matched part is itself a word of the
      corpus ("convict" in "convicted"; a stem like ``estimat`` is fine). The detail lists them.
    * ``open_end`` — a one-word alternative under 5 letters with no word boundary (``\\b``,
      ``(?<!\\w)``) before it ("ally", "roma"), so it can match the inside of a longer word even if
      it doesn't yet. (Open ends are usually stems on
      purpose; ``inside_word`` checks what they match.)
    * ``wide_window`` — the pattern has a gap of up to ``window``+ characters and ≥ ``crossing``
      of its matches span a comma, semicolon or "and": words from different clauses.
    * ``range_end`` — a pattern with digits whose matches are, in ≥ ``range_share`` of cases, one
      end of a range ("17 million" in "11 to 17 million").
    * ``undercount`` — docs the label misses where one sentence holds every content word of one
      of its alternatives within a few words of each other, ≥ ``undercount`` of the label's hits
      (at least 3): a phrasing the pattern doesn't allow.
    * ``no_cue`` — a label in one of ``stance_tables`` (tables that count a claim or stance, such
      as a plan's claims axes) with no ``cue``: it counts every mention of the name, not only
      the ones that take the stance. Give it a cue, or mark it ``findable: partial``.
    """
    X = matrix if matrix is not None else match_matrix(texts, vocab)
    n = len(X)
    rows = []
    labs = vocab.labels()
    for lab in labs:
        h = int(X[lab.key].sum())
        if h == 0:
            rows.append({"label": lab.key, "kind": "no_hits", "detail": "matches no document"})
            continue
        if n and h / n >= universal:
            rows.append({"label": lab.key, "kind": "near_universal",
                         "detail": f"matches {h}/{n} docs; try scope: first_sentence or a narrower claim"})
        alts = alternatives(lab.regex)
        if len(alts) > 1:
            for alt in alts:
                if not _is_bare_word(alt):
                    continue
                rx = re.compile(alt, re.I)
                ah = sum(1 for d in X.index[X[lab.key] == 1] if rx.search(_scope_text(lab, texts[d])))
                if ah / h >= broad:
                    rows.append({"label": lab.key, "kind": "broad_word",
                                 "detail": f"bare word {alt!r} alone matches {ah} of the label's {h} docs"})
        elif _is_bare_word(alts[0] if alts else "") and lab.table and n and h / n > 0.3:
            rows.append({"label": lab.key, "kind": "broad_word",
                         "detail": f"the whole label is the bare word {lab.regex!r}, in {h}/{n} docs"})
    by_table: dict = {}
    for lab in labs:
        by_table.setdefault(lab.table, []).append(lab.key)
    for keys in by_table.values():
        for i, a in enumerate(keys):
            sa = X[a].to_numpy().astype(bool)
            if not sa.any():
                continue
            for b in keys[i + 1:]:
                sb = X[b].to_numpy().astype(bool)
                union = (sa | sb).sum()
                if union and (sa & sb).sum() / union >= duplicate:
                    rows.append({"label": a, "kind": "duplicate", "detail": f"same docs as {b!r}"})
    for lab in labs:
        if lab.table in stance_tables and not lab.cue and lab.findable != "partial":
            rows.append({"label": lab.key, "kind": "no_cue",
                         "detail": "a stance table, but the label has no cue: it counts any mention"})
    if audit:
        rows += audit_patterns(texts, vocab, matrix=X, inside=inside, window=window, crossing=crossing,
                               range_share=range_share, undercount=undercount)
    return pd.DataFrame(rows, columns=["label", "kind", "detail"])


# --------------------------------------------------------------------------- #
# how a pattern matches: inside words, open ends, wide windows, ranges, undercount
# --------------------------------------------------------------------------- #

_LETTER = re.compile(r"[^\W\d_]")
_START_B = re.compile(r"^(?:\(\?[a-zA-Z\-]*[:)])*(?:\\b|\(\?<![^)]*\)|\^)")
_END_B = re.compile(r"(?:\\b|\(\?![^)]*\)|\$)\)*$")
_GAP = re.compile(r"(?:\.|\[\^[^\]]*\])\{\d*,(\d+)\}")
_CLAUSE = re.compile(r"[,;]|\band\b", re.I)
_RANGE_BEFORE = re.compile(r"(?:\d|million|thousand|billion|hundred)\s*(?:to|-|–|—|and)\s*$", re.I)
_RANGE_AFTER = re.compile(r"^\s*(?:to|–|—|-)\s*\d", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])[*_)\]'\"”’]*\s+|\n+")
_LETTER_RUN = re.compile(r"[^\W\d_]+")


# endings that keep a word's sense (plural, people/adjective of a place, -ation): not flagged.
# -ed, -ing, -e, -ery are flagged: "convict" → "convicted", "slav" → "slavery".
_INFLECT = {"s", "es", "'s", "’s", "n", "ns", "an", "ans", "ian", "ians", "ic", "ics", "al", "ally", "ly",
            "ism", "isms", "ist", "ists", "ation", "ations", "ion", "ions"}


def _token(text: str, i: int) -> tuple[int, int]:
    """Span of the letter run around position ``i``."""
    a = b = i
    while a > 0 and _LETTER.match(text[a - 1]):
        a -= 1
    while b < len(text) and _LETTER.match(text[b]):
        b += 1
    return a, b


def _inside_word(text: str, a: int, b: int, words: Counter) -> str:
    """The longer word a match cuts into, or ''. A match that starts mid-word always counts; one
    that ends mid-word only if what it matched is itself a word of the corpus (``words``, or its
    plural) and the rest is not an ending that keeps the sense (:data:`_INFLECT`): ``convict`` in
    "convicted", but not the stem ``estimat`` nor ``Austria`` in "Austrians"."""
    if a == b:
        return ""
    if a > 0 and _LETTER.match(text[a - 1]) and _LETTER.match(text[a]):
        ta, tb = _token(text, a)
        return text[ta:tb].lower()
    if b < len(text) and _LETTER.match(text[b]) and _LETTER.match(text[b - 1]):
        ta, tb = _token(text, b - 1)
        stem, rest = text[ta:b].lower(), text[b:tb].lower()
        if rest in _INFLECT or not (words[stem] or words[stem + "s"]):
            return ""
        return text[ta:tb].lower()
    return ""


def _open_start(alt: str, short: int = 5) -> bool:
    """A one-word alternative shorter than ``short`` letters with no boundary before it (``\\b``,
    ``(?<!\\w)``, ``^``), so it can match the inside of a longer word ("ally" in "officially",
    "roma" in "aroma"; "buchenwald" or "death camps" can't, in practice). An open end is left alone: stems such
    as ``estimat`` are on purpose, and :func:`audit_patterns` checks what open ends really match."""
    core = alt.strip()
    body = re.sub(r"^(?:\(\?[a-zA-Z\-]*:)+", "", core)
    if not re.match(r"[a-zA-Z\[]", body) or _START_B.match(core):
        return False
    first = re.match(r"(?:[a-zA-Z]|\[[^\]]*\])+", body)
    if not first or len(re.sub(r"\[[^\]]*\]", "x", first.group(0))) >= short:
        return False
    rest = re.sub(r"^(?:\\b|s\?|\)|\?)*", "", body[first.end():])
    return not rest  # one word, perhaps with a plural s? or a closing group


def _near(sent: str, rxs: list, slack: int = 3) -> bool:
    """All of ``rxs`` match in ``sent`` within len(rxs) + ``slack`` words of each other."""
    pos = []
    for rx in rxs:
        p = [sent.count(" ", 0, m.start()) for m in rx.finditer(sent)]
        if not p:
            return False
        pos.append(p)
    return any(max(min(p, key=lambda x: abs(x - i)) for p in pos) - min(min(p, key=lambda x: abs(x - i)) for p in pos)
               <= len(rxs) + slack for i in pos[0])


def _content_words(alt: str) -> list[str]:
    lit = re.sub(r"\(\?[a-zA-Z<!=\-]*:?|\\[bBsSwWdD]|\\.", " ", alt)
    lit = re.sub(r"\[[^\]]*\]\{[^}]*\}|\.\{[^}]*\}|\{[^}]*\}", " ", lit)
    lit = re.sub(r"\[([a-z])[^\]]*\]", r"\1", lit)   # [eé] → e, keeps the word whole
    words = re.findall(r"[a-zA-Z]{3,}", lit.lower())
    return [w for w in words if w not in STOP]


def audit_patterns(texts: Mapping, vocab: Vocabulary, *, matrix: pd.DataFrame | None = None,
                   inside: float = 0.05, window: int = 20, crossing: float = 0.2,
                   range_share: float = 0.05, undercount: float = 0.1) -> list[dict]:
    """The pattern checks of :func:`lint_vocabulary` (``inside_word``, ``open_end``,
    ``wide_window``, ``range_end``, ``undercount``) as rows of label, kind, detail."""
    X = matrix if matrix is not None else match_matrix(texts, vocab)
    rows: list[dict] = []
    sents: dict = {}
    vocab_words: Counter = Counter(w.lower() for t in texts.values() for w in _LETTER_RUN.findall(t))
    for lab in vocab.labels():
        alts = alternatives(lab.regex)
        opens = [x for x in alts if _open_start(x)]
        if opens:
            shown = ", ".join(repr(x) for x in opens[:4])
            rows.append({"label": lab.key, "kind": "open_end",
                         "detail": f"no word boundary before {shown}" + (" …" if len(opens) > 4 else "")
                                   + ": can match inside a longer word"})
        hit_docs = list(X.index[X[lab.key] == 1]) if lab.key in X else []
        if not hit_docs:
            continue
        n_m = n_in = n_cross = n_range = 0
        words: Counter = Counter()
        gap = any(int(g) >= window for g in _GAP.findall(lab.regex))
        cross_ex = range_ex = ""
        has_digit = bool(re.search(r"\d|\\d", lab.regex))
        for d in hit_docs:
            t = _scope_text(lab, texts[d])
            for m in lab.matches(t):
                a, b = m.span()
                n_m += 1
                w_in = _inside_word(t, a, b, vocab_words)
                if w_in:
                    n_in += 1
                    words[w_in] += 1
                if gap and _CLAUSE.search(m.group(0)):
                    n_cross += 1
                    cross_ex = cross_ex or m.group(0)
                if has_digit and (_RANGE_BEFORE.search(t[max(0, a - 30):a]) or _RANGE_AFTER.match(t[b:b + 20])):
                    n_range += 1
                    range_ex = range_ex or _snippet(t, a, b, 30)
        if n_m and n_in / n_m >= inside and n_in >= 2:
            top = ", ".join(f"{w} ({c})" for w, c in words.most_common(5))
            rows.append({"label": lab.key, "kind": "inside_word",
                         "detail": f"{n_in} of {n_m} matches are inside longer words: {top}"})
        if n_m and gap and n_cross / n_m >= crossing:
            rows.append({"label": lab.key, "kind": "wide_window",
                         "detail": f"{n_cross} of {n_m} matches span a comma, semicolon or 'and', e.g. {cross_ex[:80]!r}"})
        if n_m and n_range / n_m >= range_share:
            rows.append({"label": lab.key, "kind": "range_end",
                         "detail": f"{n_range} of {n_m} matches are one end of a range, e.g. {range_ex!r}"})
        word_sets = [ws for ws in (_content_words(a) for a in alts) if len(ws) >= 2]
        if not word_sets:
            continue
        word_rx = [[re.compile(r"\b" + re.escape(w if len(w) < 6 else w[:-2]) + r"[a-z]{0,3}\b") for w in ws]
                   for ws in word_sets]
        hit = set(hit_docs)
        near, ex = 0, ""
        for d, t in texts.items():
            if d in hit:
                continue
            if d not in sents:
                sents[d] = [x.lower() for x in _SENT_SPLIT.split(t) if x.strip()]
            for sent in (sents[d][:1] if lab.scope == "first_sentence" else sents[d]):
                if any(_near(sent, ws) for ws in word_rx):
                    near += 1
                    ex = ex or sent[:120]
                    break
        if near >= 3 and near / len(hit) >= undercount:
            rows.append({"label": lab.key, "kind": "undercount",
                         "detail": f"{near} docs missed (vs {len(hit)} hits) have a sentence with all of an "
                                   f"alternative's words, e.g. {ex!r}"})
    return rows


# --------------------------------------------------------------------------- #
# names labels against the sweep: recall, precision, ambiguous alternatives
# --------------------------------------------------------------------------- #
def name_docs(mentions: pd.DataFrame, merged: pd.DataFrame) -> dict:
    """``{(category, name): set of doc_ids}`` where the sweep found any spelling of the merged
    name, in any category (the sweep may file "French government" as a group in one answer and an
    organization in another). Spellings are compared by :func:`~flashtopic.vocab.sweep.fold`;
    mentions not found in the text are left out."""
    from flashtopic.vocab.sweep import fold

    by_fold: dict = {}
    for r in mentions[mentions["found"] != "no"].itertuples():
        by_fold.setdefault(fold(r.surface), set()).add(r.doc_id)
    out: dict = {}
    for (cat, name), g in merged.groupby(["category", "name"], sort=False):
        docs: set = set()
        for f in {fold(x) for x in g["surface"]}:
            docs |= by_fold.get(f, set())
        out[(cat, name)] = docs
    return out


def _hits(texts: Mapping, lab: Label, rx: re.Pattern) -> set:
    if rx is lab.pattern:  # the label itself: honour its cue
        return {d for d, t in texts.items() if lab.search(_scope_text(lab, t))}
    return {d for d, t in texts.items() if rx.search(_scope_text(lab, t))}


def _src_list(src) -> list[tuple]:
    """A label's sweep source(s): one (category, name), or a list of them for a merged label."""
    if not src:
        return []
    return [tuple(x) for x in src] if isinstance(src[0], (tuple, list)) else [tuple(src)]


def sweep_agreement(
    texts: Mapping,
    vocab: Vocabulary,
    sources: Mapping[str, tuple],
    mentions: pd.DataFrame,
    merged: pd.DataFrame,
) -> pd.DataFrame:
    """For each label built from a sweep name (``sources``: label key → (category, name), from
    :func:`flashtopic.vocab.plan.vocab_from_plan`), compare the docs its regex matches with the docs
    where the sweep found the name: label, n_sweep, n_regex, recall (share of the sweep's docs the
    regex finds), precision (share of the regex's docs where the sweep found the name; the sweep
    misses some mentions, so this is a lower bound), and the alternative with the most hits
    outside the sweep's docs (worst_alt, worst_alt_extra)."""
    S = name_docs(mentions, merged)
    rows = []
    for key, src in sources.items():
        if key not in vocab.keys():
            continue
        lab = vocab[key]
        s = set().union(*(S.get(x, set()) for x in _src_list(src))) & set(texts)
        r = _hits(texts, lab, lab.pattern)
        worst, wx = "", 0
        alts = alternatives(lab.regex)
        if len(alts) > 1:
            for alt in alts:
                x = len(_hits(texts, lab, re.compile(alt, re.I)) - s)
                if x > wx:
                    worst, wx = alt, x
        rows.append({"label": key, "n_sweep": len(s), "n_regex": len(r),
                     "recall": round(len(r & s) / len(s), 3) if s else None,
                     "precision": round(len(r & s) / len(r), 3) if r else None,
                     "worst_alt": worst, "worst_alt_extra": wx})
    return pd.DataFrame(rows, columns=["label", "n_sweep", "n_regex", "recall", "precision", "worst_alt",
                                       "worst_alt_extra"])


def _single_word(alt: str) -> bool:
    core = re.sub(r"\\b|\(\?-i:|\)|s\?|\['’\]\?", "", alt)
    return "[\\s" not in core and " " not in core


def tighten(
    texts: Mapping,
    vocab: Vocabulary,
    sources: Mapping[str, tuple],
    mentions: pd.DataFrame,
    merged: pd.DataFrame,
    *,
    max_extra: float = 0.5,
    min_extra: int = 5,
    keep_recall: float = 0.95,
) -> tuple[Vocabulary, pd.DataFrame]:
    """Drop ambiguous alternatives from labels built from sweep names, by a fixed rule, no LLM.

    A single-word alternative is ambiguous when at least ``min_extra`` of its docs, and more than
    ``max_extra`` of them, are docs where the sweep did not find the name (e.g. ``\\barmy\\b`` in a
    label for "French army" also matching "British army"). The sweep does not list every mention
    (common words least of all), so multi-word alternatives are only reported (``check``), not
    dropped. A single word is dropped if the label still finds
    ``keep_recall`` of the sweep docs it found before; otherwise it is kept and reported as
    ``needs_context`` (a context word, or an LLM fix, is needed). Labels whose pattern a plan wrote by
    hand (note "hand-written pattern") are left as written. Returns (vocabulary, log of
    label, alternative, action, extra, alt_hits, recall_before, recall_after)."""
    S = name_docs(mentions, merged)
    v = Vocabulary.from_dict(vocab.to_dict())
    log = []
    for key, src in sources.items():
        if key not in v.keys():
            continue
        lab = v[key]
        if "hand-written pattern" in lab.note:  # a plan's own regex is kept as written
            continue
        s = set().union(*(S.get(x, set()) for x in _src_list(src))) & set(texts)
        alts = alternatives(lab.regex)
        if len(alts) < 2 or not s:
            continue
        hits = {a: _hits(texts, lab, re.compile(a, re.I)) for a in alts}
        found_before = set().union(*hits.values()) & s
        keep = list(alts)
        for a in sorted(alts, key=lambda a: -len(hits[a] - s)):
            extra = len(hits[a] - s)
            if extra < min_extra or extra / max(len(hits[a]), 1) <= max_extra:
                continue
            if not _single_word(a):  # a multi-word phrase outside the sweep's docs is more often a sweep miss
                log.append({"label": key, "alternative": a, "action": "check", "extra": extra,
                            "alt_hits": len(hits[a]), "recall_before": None, "recall_after": None})
                continue
            rest = [b for b in keep if b != a]
            found_after = set().union(*(hits[b] for b in rest)) & s if rest else set()
            r0 = len(found_before) / len(s)
            r1 = len(found_after) / len(s)
            ok = rest and len(found_after) >= keep_recall * len(found_before)
            if ok:
                keep = rest
            log.append({"label": key, "alternative": a, "action": "dropped" if ok else "needs_context",
                        "extra": extra, "alt_hits": len(hits[a]), "recall_before": round(r0, 3),
                        "recall_after": round(r1 if ok else r0, 3)})
        if keep != alts:
            lab.regex = "|".join(keep)
            lab._rx = None
    return v.compile(), pd.DataFrame(log, columns=["label", "alternative", "action", "extra", "alt_hits",
                                                   "recall_before", "recall_after"])


# --------------------------------------------------------------------------- #
# regression examples: must_match / must_not_match on labels
# --------------------------------------------------------------------------- #

def check_examples(vocab: Vocabulary) -> pd.DataFrame:
    """Each label's ``must_match`` texts its pattern misses and ``must_not_match`` texts it finds,
    one row each: label, kind (``must_match`` / ``must_not_match``), detail (the text). Empty if
    every example holds. Scope is ignored: an example is a short text, matched whole."""
    rows = []
    for lab in vocab.labels():
        for t in lab.must_match:
            if not lab.search(t):
                rows.append({"label": lab.key, "kind": "must_match", "detail": f"misses {t!r}"})
        for t in lab.must_not_match:
            m = lab.search(t)
            if m:
                rows.append({"label": lab.key, "kind": "must_not_match", "detail": f"finds {m.group(0)!r} in {t!r}"})
    return pd.DataFrame(rows, columns=["label", "kind", "detail"])


def assert_examples(vocab: Vocabulary) -> None:
    """Raise ``AssertionError`` listing every failed example: for a project's own test of its
    vocabulary files, e.g. ``assert_examples(load_vocabulary("vocab.yaml"))`` in pytest."""
    bad = check_examples(vocab)
    if len(bad):
        raise AssertionError(f"{len(bad)} vocabulary examples fail:\n"
                             + "\n".join(f"  {r.label}: {r.kind} {r.detail}" for r in bad.itertuples()))
