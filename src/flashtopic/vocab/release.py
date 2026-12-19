"""Vocabulary releases: numbered, frozen copies of a reviewed vocabulary.

A vocabulary file is edited again and again during review. A release is what it was at one point:
``<folder>/<id>/v<N>.yaml``, never edited afterwards. It carries its own identity (id, version, a
hash of its patterns) and where it came from, so it can leave the repository it was made in, and
:func:`flashtopic.vocab.pipeline.count_vocabulary` gives the same tables from it and the same
answers, now or later.

The file has two parts::

    release:
      format: flashtopic-vocab-release/1
      id: breakfast
      version: 2
      title: What do people eat for breakfast?
      prompts: [What do people eat for breakfast?]
      content_hash: sha256:...      # of `tables` (see content_hash): the release's identity
      created_at: '2030-01-31T12:00:00+00:00'
      supersedes: 1
      changes: Porridge merged into Oatmeal.
      source: {repo: my-project, commit: ..., vocab: vocab/breakfast.yaml}
      built_with: {flashtopic: 0.9.0}
      answers: {n_docs: 800, hash: sha256:...}
    tables:                         # a vocabulary, every label written out in full

Shared concepts are written out as their patterns, so a release needs no other file.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from flashtopic.vocab.vocabulary import Vocabulary

FORMAT = "flashtopic-vocab-release/1"
REQUIRED = ("format", "id", "version", "title", "prompts", "content_hash", "created_at", "source", "built_with")
_ID = re.compile(r"[a-z0-9_]+")
_FILE = re.compile(r"v([1-9]\d*)\.yaml")


class ReleaseError(ValueError):
    """A release can't be written, or a release file is not what it says it is."""


@dataclass
class Release:
    header: dict
    vocab: Vocabulary
    path: Path | None = None

    @property
    def version(self) -> int:
        return self.header["version"]

    @property
    def content_hash(self) -> str:
        return self.header["content_hash"]


def release_tables(vocab: Vocabulary) -> dict:
    """The ``tables`` part of a release: every label as a mapping, defaults written out."""
    out: dict = {}
    for t in vocab.tables.values():
        labels = {}
        for lab in t.labels.values():
            labels[lab.name] = {
                "regex": lab.regex, "scope": lab.scope,
                **({"cue": lab.cue, "within": lab.within} if lab.cue else {}),
                "findable": lab.findable,
                **({"was": list(lab.was)} if lab.was else {}),
                **({"note": lab.note} if lab.note else {}),
                **({"must_match": list(lab.must_match)} if lab.must_match else {}),
                **({"must_not_match": list(lab.must_not_match)} if lab.must_not_match else {}),
            }
        out[t.name] = {**({"covers": list(t.covers)} if t.covers else {}), "labels": labels}
    return out


def content_hash(tables: Vocabulary | Mapping) -> str:
    """``sha256:<hex>`` of a vocabulary (or of a release's ``tables`` as parsed): the UTF-8 bytes
    of its JSON in file order, no spaces, non-ASCII kept. Table and label order count (they are
    the row order); so do notes and examples. Comments and YAML layout don't."""
    if isinstance(tables, Vocabulary):
        tables = release_tables(tables)
    return "sha256:" + hashlib.sha256(
        json.dumps(tables, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def answers_hash(texts: Mapping, groups: Mapping) -> str:
    """``sha256:<hex>`` of the answers counted: one JSON line ``[id, group, text]`` per answer,
    sorted by id as text, so the order they were read in doesn't matter."""
    h = hashlib.sha256()
    for d in sorted(texts, key=str):
        h.update(json.dumps([str(d), groups.get(d, ""), texts[d]], ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        h.update(b"\n")
    return "sha256:" + h.hexdigest()


def _git(folder: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True)
    except OSError:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _git_status(f: Path) -> str:
    """``git status --porcelain`` of one file; ReleaseError with git's own message if git fails."""
    try:
        r = subprocess.run(["git", "-C", str(f.parent), "status", "--porcelain", "--", f.name],
                           capture_output=True, text=True)
    except OSError as e:
        raise ReleaseError(f"git could not run: {e}") from e
    if r.returncode != 0:
        raise ReleaseError(f"git status failed for {f}: {(r.stderr or r.stdout).strip() or f'exit {r.returncode}'}")
    return r.stdout.strip()


def git_source(vocab_path: str | Path, *others: str | Path) -> dict:
    """Where a vocabulary file is in git: ``{repo, commit, vocab}``, plus ``others`` (the shared
    concepts file, say) as ``uses``. Raises :class:`ReleaseError` if any of them is not committed
    as it is now: the commit has to hold exactly what is released."""
    p = Path(vocab_path).resolve()
    top = _git(p.parent, "rev-parse", "--show-toplevel")
    commit = _git(p.parent, "rev-parse", "HEAD")
    if not top or not commit:
        raise ReleaseError(f"{p} is not in a git repository with a commit; a release records the commit it came from")
    names = []
    for f in (p, *(Path(o).resolve() for o in others)):
        if not f.is_relative_to(Path(top).resolve()):
            raise ReleaseError(f"{f} is outside the repository {top}; a release records one commit")
        if _git(f.parent, "ls-files", "--error-unmatch", "--", f.name) is None:
            raise ReleaseError(f"{f} is not tracked by git; commit it first")
        if _git_status(f) != "":
            raise ReleaseError(f"{f} has uncommitted changes; commit them first")
        names.append(f.relative_to(Path(top).resolve()).as_posix())
    return {"repo": Path(top).name, "commit": commit, "vocab": names[0], **({"uses": names[1:]} if others else {})}


def _parse(path: Path) -> Release:
    import yaml

    try:
        d = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ReleaseError(f"{path} is not valid YAML: {e}") from e
    if not isinstance(d, dict) or set(d) != {"release", "tables"} or not isinstance(d["release"], dict):
        raise ReleaseError(f"{path} must have exactly two parts, 'release' and 'tables'")
    h = d["release"]
    if h.get("format") != FORMAT:
        raise ReleaseError(f"{path}: format {h.get('format')!r} is not {FORMAT!r}")
    if missing := [k for k in REQUIRED if h.get(k) in (None, "")]:
        raise ReleaseError(f"{path}: the header has no {', '.join(missing)}")
    if type(h["version"]) is not int or h["version"] < 1:
        raise ReleaseError(f"{path}: version must be a whole number from 1, not {h['version']!r}")
    if content_hash(d["tables"]) != h["content_hash"]:
        raise ReleaseError(f"{path} was edited after it was released (its patterns no longer match content_hash); "
                           "restore it from git, and release changes as a new version")
    try:
        vocab = Vocabulary.from_dict({"tables": d["tables"]}).compile()
    except ValueError as e:
        raise ReleaseError(f"{path}: {e}") from e
    return Release(h, vocab, path)


def load_release(path: str | Path) -> Release:
    """Read and check a release file: its format, header, content hash, every pattern and every
    ``must_match`` / ``must_not_match`` example. Raises :class:`ReleaseError` on the first problem."""
    from flashtopic.vocab.checks import check_examples

    path = Path(path)
    r = _parse(path)
    m = _FILE.fullmatch(path.name)
    if m and int(m[1]) != r.version:
        raise ReleaseError(f"{path} says it is version {r.version}")
    bad = check_examples(r.vocab)
    if len(bad):
        b = bad.iloc[0]
        raise ReleaseError(f"{path}: {b.label}: {b.kind} {b.detail}" + (f" (and {len(bad) - 1} more)" if len(bad) > 1 else ""))
    return r


def release_path(folder: str | Path, version: int) -> Path:
    return Path(folder) / f"v{version}.yaml"


def list_releases(folder: str | Path) -> list[Path]:
    """The release files in one id's folder, by version."""
    d = Path(folder)
    found = [(int(m[1]), p) for p in (d.iterdir() if d.is_dir() else ()) if (m := _FILE.fullmatch(p.name))]
    return [p for _, p in sorted(found)]


def write_release(vocab: Vocabulary, folder: str | Path, *, id: str, title: str, prompts: Sequence[str],
                  source: Mapping, answers: Mapping | None = None, changes: str = "") -> Release:
    """Freeze ``vocab`` as the next version in ``folder`` (one id's folder). ``source`` says where
    it came from (:func:`git_source`); ``answers`` is ``{n_docs, hash}`` of the answers it was
    checked against (:func:`answers_hash`). Refuses when an example fails, when nothing changed
    since the last version, or when an earlier version is missing or was edited. An existing file
    is never overwritten."""
    import yaml

    from flashtopic import __version__
    from flashtopic.vocab.checks import check_examples

    if not _ID.fullmatch(id):
        raise ReleaseError(f"a release id may hold only a-z, 0-9 and _, not {id!r}")
    if not vocab.labels():
        raise ReleaseError("the vocabulary has no labels")
    for x in [*vocab.tables, *(lab.name for lab in vocab.labels())]:
        if ": " in x:
            raise ReleaseError(f"the name {x!r} contains ': ', which separates table and label in the output")
    vocab.compile()
    bad = check_examples(vocab)
    if len(bad):
        raise ReleaseError("examples fail:\n" + "\n".join(f"  {b.label}: {b.kind} {b.detail}" for b in bad.itertuples()))
    earlier = [load_release(p) for p in list_releases(folder)]
    if [r.version for r in earlier] != list(range(1, len(earlier) + 1)):
        raise ReleaseError(f"{folder} has versions {[r.version for r in earlier]}; restore the missing ones from git")
    if earlier and earlier[-1].header["id"] != id:
        raise ReleaseError(f"{folder} holds releases of {earlier[-1].header['id']!r}, not {id!r}")
    tables = release_tables(vocab)
    digest = content_hash(tables)
    if earlier and earlier[-1].content_hash == digest:
        raise ReleaseError(f"nothing changed since v{earlier[-1].version}")
    version = len(earlier) + 1
    header = {"format": FORMAT, "id": id, "version": version, "title": title, "prompts": [str(p) for p in prompts],
              "content_hash": digest, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              **({"supersedes": version - 1} if earlier else {}), **({"changes": changes} if changes else {}),
              "source": dict(source), "built_with": {"flashtopic": __version__},
              **({"answers": dict(answers)} if answers else {})}
    if missing := [k for k in REQUIRED if not header.get(k)]:
        raise ReleaseError(f"a release needs {', '.join(missing)}")

    class Dumper(yaml.SafeDumper):
        def ignore_aliases(self, data):  # no &id001 anchors in a file other programs read
            return True

    text = (f"# Release {version} of {id}. Never edit this file: change {source.get('vocab', 'the vocabulary')} and release again.\n"
            + yaml.dump({"release": header, "tables": tables}, Dumper=Dumper, allow_unicode=True, sort_keys=False, width=1000))
    back = yaml.safe_load(text)["tables"]
    if content_hash(back) != digest:
        raise ReleaseError("the vocabulary does not survive a round trip through YAML; this is a flashtopic bug")
    path = release_path(folder, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
    return Release(header, vocab, path)
