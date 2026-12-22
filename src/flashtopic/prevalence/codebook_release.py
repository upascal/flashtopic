"""Codebook set releases: numbered, frozen copies of a set of codebooks and their set rules.

The codebook counterpart of :mod:`flashtopic.vocab.release`. Codebooks and set rules get edited
during review. A release records what they were at one point: ``<folder>/v<N>.json``, never
edited afterwards. Gold labels, judge verdicts and estimates say which release they used, so
human labels and the judge can be shown to have used the same definitions.

    {"release": {"format": "flashtopic-codebook-release/1", "id": "facts", "version": 2,
                 "title": "...", "content_hash": "sha256:...", "created_at": "...",
                 "supersedes": 1, "changes": "...",
                 "source": {"repo": ..., "commit": ..., "files": [...]},
                 "built_with": {"flashtopic": "0.10.0"},
                 "codebook_hashes": {"<topic id>": "<codebook_hash(cb, rules)>", ...}},
     "rules": "<the set rules, sent with every codebook>",
     "codebooks": [<Codebook.to_dict() without "frozen">, ...]}

A release is a person's decision. :func:`write_release` needs ``confirm``: the 8-character
hash that :func:`release_status` shows for exactly these codebooks and rules. A program or
agent should stop at the status and leave the confirm to a person. :func:`load_release` checks the
format, the hash and the version, then returns codebooks frozen under the release's rules, so
the judges (``check_frozen``) refuse them with any other rules. :func:`diff_releases` says what
changed between two releases, or between a release and the working copy.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from flashtopic.prevalence.codebook import (
    Codebook, codebook_hash, from_markdown, normalize_rules, render,
)

FORMAT = "flashtopic-codebook-release/1"
REQUIRED = ("format", "id", "version", "title", "content_hash", "created_at", "source", "built_with")
_ID = re.compile(r"[a-z0-9_]+")
_FILE = re.compile(r"v([1-9]\d*)\.json")


class CodebookReleaseError(ValueError):
    """A release can't be written, or a release file is not what it says it is."""


def _entry(cb: Codebook) -> dict:
    d = cb.to_dict()
    d.pop("frozen", None)  # the freeze is the release's to set, not part of the content
    return d


def set_content_hash(codebooks: Sequence[Codebook], rules: str | None) -> str:
    """``sha256:<hex>`` of a codebook set: the UTF-8 JSON of ``{"rules", "codebooks"}`` with no
    spaces, non-ASCII kept. Codebook order counts, and so does every field (notes included)
    except ``frozen``. Rules count after stripping surrounding whitespace."""
    payload = {"rules": normalize_rules(rules), "codebooks": [_entry(c) for c in codebooks]}
    return "sha256:" + hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def hash8(content_hash: str) -> str:
    """The short form a person confirms: the first 8 hex digits."""
    return content_hash.removeprefix("sha256:")[:8]


@dataclass
class CodebookRelease:
    header: dict
    rules: str
    codebooks: list[Codebook]
    path: Path | None = None
    _by_id: dict[str, Codebook] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._by_id = {c.topic_id: c for c in self.codebooks}

    @property
    def id(self) -> str:
        return self.header["id"]

    @property
    def version(self) -> int:
        return self.header["version"]

    @property
    def content_hash(self) -> str:
        return self.header["content_hash"]

    @property
    def label(self) -> str:
        """``<id>@v<N>``: what to record next to labels and verdicts made with this release."""
        return f"{self.id}@v{self.version}"

    def codebook(self, topic_id: str) -> Codebook:
        return self._by_id[topic_id]


def read_codebook_folder(folder: str | Path, rules_file: str | None = "rules.md"
                         ) -> tuple[list[Codebook], str]:
    """A folder of codebook markdown files (the :func:`~flashtopic.prevalence.codebook.to_markdown`
    format) plus an optional rules file: ``(codebooks sorted by file name, rules text)``. Each file's
    title id must match its file name."""
    folder = Path(folder)
    cbs = []
    for f in sorted(folder.glob("*.md")):
        if rules_file and f.name == rules_file:
            continue
        cb = from_markdown(f.read_text(encoding="utf-8"))
        if cb.topic_id != f.stem:
            raise CodebookReleaseError(f"{f}: its title says {cb.topic_id!r}, its file name {f.stem!r}")
        cbs.append(cb)
    rules = ""
    if rules_file and (folder / rules_file).exists():
        rules = (folder / rules_file).read_text(encoding="utf-8")
    return cbs, normalize_rules(rules)


def git_source(*files: str | Path) -> dict:
    """Where the source files are in git: ``{repo, commit, files}``. Raises
    :class:`CodebookReleaseError` if any file isn't committed exactly as it is now."""
    from flashtopic.vocab.release import ReleaseError, _git, _git_status

    paths = [Path(f).resolve() for f in files]
    if not paths:
        raise CodebookReleaseError("name the files the codebooks and rules were read from")
    top = _git(paths[0].parent, "rev-parse", "--show-toplevel")
    commit = _git(paths[0].parent, "rev-parse", "HEAD")
    if not top or not commit:
        raise CodebookReleaseError(f"{paths[0]} is not in a git repository with a commit")
    names = []
    for f in paths:
        if not f.is_relative_to(Path(top).resolve()):
            raise CodebookReleaseError(f"{f} is outside the repository {top}; a release records one commit")
        if _git(f.parent, "ls-files", "--error-unmatch", "--", f.name) is None:
            raise CodebookReleaseError(f"{f} is not tracked by git; commit it first")
        try:
            dirty = _git_status(f)
        except ReleaseError as e:
            raise CodebookReleaseError(str(e)) from e
        if dirty:
            raise CodebookReleaseError(f"{f} has uncommitted changes; commit them first")
        names.append(f.relative_to(Path(top).resolve()).as_posix())
    return {"repo": Path(top).name, "commit": commit, "files": names}


def _check_set(codebooks: Sequence[Codebook]) -> None:
    if not codebooks:
        raise CodebookReleaseError("the set has no codebooks")
    ids = [c.topic_id for c in codebooks]
    if dupes := sorted({i for i in ids if ids.count(i) > 1}):
        raise CodebookReleaseError(f"duplicate codebook ids: {dupes}")


def _parse(path: Path) -> CodebookRelease:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise CodebookReleaseError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(d, dict) or set(d) != {"release", "rules", "codebooks"} \
            or not isinstance(d["release"], dict):
        raise CodebookReleaseError(f"{path} must have exactly three parts: release, rules, codebooks")
    h = d["release"]
    if h.get("format") != FORMAT:
        raise CodebookReleaseError(f"{path}: format {h.get('format')!r} is not {FORMAT!r}")
    if missing := [k for k in REQUIRED if h.get(k) in (None, "")]:
        raise CodebookReleaseError(f"{path}: the header has no {', '.join(missing)}")
    if type(h["version"]) is not int or h["version"] < 1:
        raise CodebookReleaseError(f"{path}: version must be a whole number from 1, not {h['version']!r}")
    try:
        cbs = [Codebook(**c) for c in d["codebooks"]]
    except (TypeError, ValueError) as e:
        raise CodebookReleaseError(f"{path}: {e}") from e
    rules = d["rules"] if isinstance(d["rules"], str) else ""
    if set_content_hash(cbs, rules) != h["content_hash"]:
        raise CodebookReleaseError(
            f"{path} was edited after it was released (its codebooks or rules no longer match "
            "content_hash); restore it from git, and release changes as a new version")
    for c in cbs:
        c.frozen = codebook_hash(c, rules)
    return CodebookRelease(h, normalize_rules(rules), cbs, path)


def load_release(path: str | Path) -> CodebookRelease:
    """Read and check a release file. Its codebooks come back frozen under its rules: pass
    ``rules=release.rules`` to the judges, which refuse any other rules."""
    path = Path(path)
    r = _parse(path)
    m = _FILE.fullmatch(path.name)
    if m and int(m[1]) != r.version:
        raise CodebookReleaseError(f"{path} says it is version {r.version}")
    return r


def release_path(folder: str | Path, version: int) -> Path:
    return Path(folder) / f"v{version}.json"


def list_releases(folder: str | Path) -> list[Path]:
    """The release files in one set's folder, by version."""
    d = Path(folder)
    found = [(int(m[1]), p) for p in (d.iterdir() if d.is_dir() else ()) if (m := _FILE.fullmatch(p.name))]
    return [p for _, p in sorted(found)]


def latest_release(folder: str | Path) -> CodebookRelease | None:
    files = list_releases(folder)
    return load_release(files[-1]) if files else None


def _earlier(folder: str | Path) -> list[CodebookRelease]:
    earlier = [load_release(p) for p in list_releases(folder)]
    if [r.version for r in earlier] != list(range(1, len(earlier) + 1)):
        raise CodebookReleaseError(f"{folder} has versions {[r.version for r in earlier]}; "
                                   "restore the missing ones from git")
    return earlier


def release_status(codebooks: Sequence[Codebook], rules: str | None, folder: str | Path) -> dict:
    """``{status, hash8, content_hash, version}`` of a working copy against its releases:
    ``unreleased`` (no release yet), ``released`` (the latest release holds exactly this), or
    ``changed``. ``hash8`` is what a person passes as ``confirm`` to release it."""
    _check_set(codebooks)
    digest = set_content_hash(codebooks, rules)
    earlier = _earlier(folder)
    last = earlier[-1] if earlier else None
    status = "unreleased" if last is None else "released" if last.content_hash == digest else "changed"
    return {"status": status, "hash8": hash8(digest), "content_hash": digest,
            "version": last.version if last else None}


def write_release(codebooks: Sequence[Codebook], rules: str | None, folder: str | Path, *,
                  id: str, title: str, source: Mapping, confirm: str,
                  changes: str = "") -> CodebookRelease:
    """Freeze the set as the next version in ``folder`` (one set's folder).

    ``confirm`` must be the ``hash8`` that :func:`release_status` shows for exactly these
    codebooks and rules: the person's approval. ``source`` says where they came from
    (:func:`git_source`). Refuses a wrong confirm, a set that hasn't changed since the last
    version, a missing or edited earlier version, or another set's folder. An existing file
    is never overwritten."""
    from flashtopic import __version__

    if not _ID.fullmatch(id):
        raise CodebookReleaseError(f"a release id may hold only a-z, 0-9 and _, not {id!r}")
    _check_set(codebooks)
    r = normalize_rules(rules)
    digest = set_content_hash(codebooks, r)
    if confirm.strip().lower() != hash8(digest):
        raise CodebookReleaseError(f"confirm {confirm!r} does not match the set as it is now "
                                   f"({hash8(digest)}); check release_status and diff_releases first")
    earlier = _earlier(folder)
    if earlier and earlier[-1].id != id:
        raise CodebookReleaseError(f"{folder} holds releases of {earlier[-1].id!r}, not {id!r}")
    if earlier and earlier[-1].content_hash == digest:
        raise CodebookReleaseError(f"nothing changed since v{earlier[-1].version}")
    version = len(earlier) + 1
    header = {"format": FORMAT, "id": id, "version": version, "title": title,
              "content_hash": digest,
              "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              **({"supersedes": version - 1} if earlier else {}),
              **({"changes": changes} if changes else {}),
              "source": dict(source), "built_with": {"flashtopic": __version__},
              "codebook_hashes": {c.topic_id: codebook_hash(c, r) for c in codebooks}}
    if missing := [k for k in REQUIRED if not header.get(k)]:
        raise CodebookReleaseError(f"a release needs {', '.join(missing)}")
    text = json.dumps({"release": header, "rules": r, "codebooks": [_entry(c) for c in codebooks]},
                      ensure_ascii=False, indent=2) + "\n"
    path = release_path(folder, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
    return load_release(path)


def diff_releases(old: CodebookRelease, new: CodebookRelease | tuple[Sequence[Codebook], str]) -> str:
    """What changed from ``old`` to ``new`` (a release, or a working copy ``(codebooks, rules)``):
    codebooks added and removed, a unified diff of each changed codebook as the judge sees it
    (``render``), and of the rules. ``""`` when the judge would be shown the same thing; notes
    and other fields the judge never sees don't show up here, though they change the hash."""
    if isinstance(new, CodebookRelease):
        new_cbs, new_rules, new_name = new.codebooks, new.rules, new.label
    else:
        new_cbs, new_rules, new_name = list(new[0]), normalize_rules(new[1]), "working copy"
    a = {c.topic_id: render(c) for c in old.codebooks}
    b = {c.topic_id: render(c) for c in new_cbs}
    out: list[str] = []
    if added := [i for i in b if i not in a]:
        out.append(f"added: {', '.join(added)}")
    if removed := [i for i in a if i not in b]:
        out.append(f"removed: {', '.join(removed)}")

    def udiff(x: str, y: str, name: str) -> list[str]:
        return list(difflib.unified_diff(x.splitlines(), y.splitlines(), f"{old.label} {name}",
                                         f"{new_name} {name}", lineterm=""))

    if old.rules != new_rules:
        out += udiff(old.rules, new_rules, "rules")
    for i in a:
        if i in b and a[i] != b[i]:
            out += udiff(a[i], b[i], i)
    return "\n".join(out)
