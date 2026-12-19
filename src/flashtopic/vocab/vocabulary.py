"""A controlled vocabulary as a data file: table → label → case-insensitive regex.

YAML (or JSON) layout::

    tables:
      Perpetrators:
        covers: [group:perpetrator, organization]   # sweep categories for the coverage check
        labels:
          CUP / Young Turks: 'committee of union and progress|\\bcup\\b|young turks?'
          Opens with 6M:
            regex: '\\b(6|six) million\\b'
            scope: first_sentence                    # match the first sentence only
            note: anything you like

A label is either a bare regex string or a mapping with ``regex`` and optional ``scope``
(``text``, the default, or ``first_sentence``), ``note``, ``findable`` (``yes``, the
default, or ``partial``: the pattern catches common phrasings of a claim but not paraphrase,
so its count is a lower-bound proxy, not a measure of the concept), and regression examples
``must_match`` / ``must_not_match`` (lists of short texts the pattern must or must not find,
checked by :func:`flashtopic.vocab.checks.check_examples`)::

          Released convicts:
            regex: '\\bconvicts\\b|released prisoners'
            must_match: [convicts were released]
            must_not_match: [he was convicted]

A label can also require a ``cue``: a second regex that must match in the same sentence
(``within: sentence``, the default) or clause (``within: clause``, split at , ; : and dashes) as
the label's own match. That separates a stance from a mention::

          France recognizes:
            regex: '\\bfrance\\b|\\bfrench\\b'
            cue: 'recogni[sz]'

``was`` lists a label's earlier names (after a rename or a merge), so a comparison with an older
version pairs the rows up. ``concept: <name>`` instead of ``regex`` takes the pattern and
examples of a shared concept (see :func:`flashtopic.vocab.plan.load_concepts`); pass the concepts
to :func:`load_vocabulary`::

          Overcast:
            concept: Cloudy weather
            was: [Grey skies]

Table and label order is the report's row order. ``covers`` entries are sweep categories; ``group:<role>`` limits a
category to sweep rows with that role.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SCOPES = ("text", "first_sentence")
FINDABLE = ("yes", "partial")
WITHIN = ("sentence", "clause")
_END = r"[.!?](?=[\s*_)\]'\"”’]|$)|\n"
_BOUND = {"sentence": re.compile(_END), "clause": re.compile(_END + r"|[,;:]|\s[—–-]\s|—")}


@dataclass
class Label:
    table: str
    name: str
    regex: str
    scope: str = "text"
    note: str = ""
    findable: str = "yes"
    must_match: list[str] = field(default_factory=list)
    must_not_match: list[str] = field(default_factory=list)
    cue: str = ""
    within: str = "sentence"
    was: list[str] = field(default_factory=list)
    _rx: re.Pattern | None = field(default=None, repr=False, compare=False)
    _cue_rx: re.Pattern | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.scope not in SCOPES:
            raise ValueError(f"{self.table}: {self.name}: scope must be one of {SCOPES}, not {self.scope!r}")
        if self.findable not in FINDABLE:
            raise ValueError(f"{self.table}: {self.name}: findable must be one of {FINDABLE}, not {self.findable!r}")
        if self.within not in WITHIN:
            raise ValueError(f"{self.table}: {self.name}: within must be one of {WITHIN}, not {self.within!r}")

    @property
    def key(self) -> str:
        return f"{self.table}: {self.name}"

    @property
    def pattern(self) -> re.Pattern:
        if self._rx is None:
            try:
                self._rx = re.compile(self.regex, re.I)
            except re.error as e:
                raise ValueError(f"{self.key}: bad regex {self.regex!r}: {e}") from e
        return self._rx

    @property
    def cue_pattern(self) -> re.Pattern | None:
        if self.cue and self._cue_rx is None:
            try:
                self._cue_rx = re.compile(self.cue, re.I)
            except re.error as e:
                raise ValueError(f"{self.key}: bad cue {self.cue!r}: {e}") from e
        return self._cue_rx if self.cue else None

    def matches(self, text: str):
        """The pattern's matches in ``text`` (already scoped), keeping only those with the cue in
        the same sentence or clause when the label has a cue."""
        cue = self.cue_pattern
        for m in self.pattern.finditer(text):
            if cue is None:
                yield m
                continue
            bound = _BOUND[self.within]
            a = 0
            for x in bound.finditer(text, 0, m.start()):
                a = x.end()
            e = bound.search(text, m.end())
            if cue.search(text, a, e.start() if e else len(text)):
                yield m

    def search(self, text: str) -> re.Match | None:
        """The first of :meth:`matches`, or None."""
        return next(self.matches(text), None)


@dataclass
class Table:
    name: str
    labels: dict[str, Label] = field(default_factory=dict)
    covers: list[str] = field(default_factory=list)


@dataclass
class Vocabulary:
    tables: dict[str, Table] = field(default_factory=dict)

    # ---- access ---------------------------------------------------------- #
    def labels(self) -> list[Label]:
        return [lab for t in self.tables.values() for lab in t.labels.values()]

    def keys(self) -> list[str]:
        return [lab.key for lab in self.labels()]

    def __getitem__(self, key: str) -> Label:
        table, name = key.split(": ", 1)
        return self.tables[table].labels[name]

    def add(self, table: str, name: str, regex: str, *, scope: str = "text", note: str = "",
            findable: str = "yes", must_match: list[str] | None = None,
            must_not_match: list[str] | None = None, cue: str = "", within: str = "sentence",
            was: list[str] | None = None) -> Label:
        t = self.tables.setdefault(table, Table(table))
        lab = Label(table, name, regex, scope, note, findable, [str(x) for x in must_match or []],
                    [str(x) for x in must_not_match or []], str(cue or ""), within or "sentence",
                    [str(x) for x in was or []])
        t.labels[name] = lab
        return lab

    def compile(self) -> "Vocabulary":
        """Compile every regex now (raises on the first bad one, naming its label)."""
        for lab in self.labels():
            lab.pattern
            lab.cue_pattern
        return self

    # ---- (de)serialise --------------------------------------------------- #
    def to_dict(self) -> dict:
        out: dict = {"tables": {}}
        for t in self.tables.values():
            labs = {}
            for lab in t.labels.values():
                if (lab.scope == "text" and not lab.note and lab.findable == "yes" and not lab.must_match
                        and not lab.must_not_match and not lab.cue and not lab.was):
                    labs[lab.name] = lab.regex
                else:
                    labs[lab.name] = {"regex": lab.regex, **({"scope": lab.scope} if lab.scope != "text" else {}),
                                      **({"findable": lab.findable} if lab.findable != "yes" else {}),
                                      **({"cue": lab.cue} if lab.cue else {}),
                                      **({"within": lab.within} if lab.cue and lab.within != "sentence" else {}),
                                      **({"was": list(lab.was)} if lab.was else {}),
                                      **({"note": lab.note} if lab.note else {}),
                                      **({"must_match": list(lab.must_match)} if lab.must_match else {}),
                                      **({"must_not_match": list(lab.must_not_match)} if lab.must_not_match else {})}
            out["tables"][t.name] = {**({"covers": list(t.covers)} if t.covers else {}), "labels": labs}
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "Vocabulary":
        v = cls()
        for tname, spec in (d.get("tables") or {}).items():
            spec = spec or {}
            v.tables[tname] = Table(tname, covers=list(spec.get("covers") or []))
            for name, lab in (spec.get("labels") or {}).items():
                rx = lab.get("regex") if isinstance(lab, dict) else lab
                if isinstance(rx, (int, float)) and not isinstance(rx, bool):
                    raise ValueError(f"{tname}: {name}: the pattern {rx!r} was read as a number; put it in quotes "
                                     "(for example '1945'), so YAML keeps it as written")
                if isinstance(lab, str):
                    v.add(tname, name, lab)
                elif not isinstance(lab, dict) or not isinstance(rx, str):
                    why = (f"takes its pattern from the concept {lab['concept']!r}; load it with the concepts"
                           if isinstance(lab, dict) and lab.get("concept") else "has no regex")
                    raise ValueError(f"{tname}: {name} {why}")
                else:
                    v.add(tname, name, lab["regex"], scope=lab.get("scope", "text"), note=lab.get("note", ""),
                          findable=_findable(lab.get("findable", "yes"), f"{tname}: {name}"),
                          must_match=lab.get("must_match"),
                          must_not_match=lab.get("must_not_match"), cue=lab.get("cue", ""),
                          within=lab.get("within", "sentence"), was=lab.get("was"))
        return v

    @classmethod
    def from_tables(cls, tables: dict, lead: set | None = None, covers: dict | None = None) -> "Vocabulary":
        """From Python dicts ``{table: {label: regex}}`` plus a set of first-sentence
        ``(table, label)`` pairs and ``{table: [sweep categories]}`` (the caller's TABLES / LEAD /
        SWEEP layout)."""
        v = cls()
        for tname, labs in tables.items():
            v.tables[tname] = Table(tname, covers=list((covers or {}).get(tname, [])))
            for name, rx in labs.items():
                v.add(tname, name, rx, scope="first_sentence" if (tname, name) in (lead or set()) else "text")
        return v


def _findable(x, where: str) -> str:
    """``yes`` or ``partial``. YAML reads a bare yes as true, so that is yes too, and so is the
    string 'True' that earlier versions of the LLM review step wrote for it."""
    if x is True or x in ("yes", "True", "true"):
        return "yes"
    if x == "partial":
        return "partial"
    raise ValueError(f"{where}: findable is yes (the default) or partial, not {x!r}")


def load_vocabulary(path: str | Path, concepts=None) -> Vocabulary:
    """Read a vocabulary file. ``concepts`` (a path or dict, see
    :func:`flashtopic.vocab.plan.load_concepts`) fills in labels written as ``concept: <name>``."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".json":
        d = json.loads(text)
    else:
        import yaml

        d = yaml.safe_load(text)
    if not isinstance(d, dict):
        raise ValueError(f"{p} must be a mapping with 'tables'")
    if concepts is not None:
        from flashtopic.vocab.plan import fill_concepts

        d = fill_concepts(d, concepts)
    return Vocabulary.from_dict(d).compile()


def save_vocabulary(v: Vocabulary, path: str | Path, *, header: str = "") -> Path:
    """Write YAML (or JSON for a ``.json`` path). ``header`` goes in as a comment block."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix == ".json":
        p.write_text(json.dumps(v.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p
    import yaml

    body = yaml.safe_dump(v.to_dict(), allow_unicode=True, sort_keys=False, width=1000)
    head = "".join(f"# {line}\n" if line else "#\n" for line in header.splitlines())
    p.write_text(head + body, encoding="utf-8")
    return p
