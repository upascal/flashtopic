"""Refuse project data in this repository.

flashtopic is a public library. The corpora, model answers, labels, caches and
scripts of projects that use it live in their own repositories, never here. This check
runs as the pre-commit hook (``--staged``) and in CI (every tracked file).

  python3 scripts/check_no_project_data.py            # all tracked files (CI)
  python3 scripts/check_no_project_data.py --staged   # what is about to be committed

It fails on:
  - a data-like file type (.jsonl, .csv, .parquet, .npy, ...; .json outside tests/)
  - any file under a data/, runs/ or cache/ folder, or a .env file
  - any file over MAX_BYTES
  - a path or text containing a blocked term (see below)

Blocked terms (names of projects that use flashtopic, their folders, topic words) are
not kept in this repository: the library never names the projects that use it. They come from a local,
git-ignored ``.blocked-terms`` file at the repository root (one per line, ``#`` comments)
and from the ``BLOCKED_TERMS`` environment variable (comma-separated; CI can set it from
a repository variable). With neither, only the generic checks run.

Turn the hook on once per clone: ``git config core.hooksPath .githooks``
(scripts/dev-setup.sh does it). A hook can be skipped; CI cannot.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

MAX_BYTES = 300_000
DATA_SUFFIXES = {
    ".jsonl", ".ndjson", ".csv", ".tsv", ".parquet", ".feather", ".arrow", ".npy", ".npz",
    ".pkl", ".pickle", ".duckdb", ".db", ".sqlite", ".sqlite3", ".xlsx", ".xls", ".h5", ".hdf5",
}
DATA_DIRS = {"data", "runs", "cache", ".cache"}
ROOT = Path(__file__).resolve().parents[1]


def blocked_terms(root: Path = ROOT) -> list[str]:
    """Lower-cased blocked terms from ``.blocked-terms`` and ``BLOCKED_TERMS``; empty if neither."""
    lines = []
    f = root / ".blocked-terms"
    if f.is_file():
        lines = [ln.split("#", 1)[0] for ln in f.read_text(encoding="utf-8").splitlines()]
    lines += os.environ.get("BLOCKED_TERMS", "").split(",")
    return sorted({t.strip().lower() for t in lines if t.strip()})


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def files(staged: bool) -> list[str]:
    if staged:
        out = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    else:
        out = git("ls-files", "-z")
    return [f for f in out.decode().split("\0") if f]


def blob(path: str, staged: bool) -> bytes:
    if staged:
        return git("show", f":{path}")
    with open(path, "rb") as fh:
        return fh.read()


def problems(path: str, data: bytes, terms: list[str] = ()) -> list[str]:
    p = PurePosixPath(path)
    out = []
    suffix = p.suffix.lower()
    if suffix in DATA_SUFFIXES:
        out.append(f"data file type {suffix}")
    if suffix == ".json" and p.parts[0] != "tests":
        out.append(".json outside tests/")
    if p.name == ".env" or p.name.startswith(".env.") and p.name != ".env.example":
        out.append("environment file")
    hit = DATA_DIRS.intersection(p.parts[:-1])
    if hit:
        out.append(f"inside a {sorted(hit)[0]}/ folder")
    if len(data) > MAX_BYTES:
        out.append(f"{len(data) // 1000} KB (limit {MAX_BYTES // 1000} KB)")
    text = path.lower() + "\n" + data.decode("utf-8", errors="ignore").lower()
    hits = [t for t in terms if t in text]
    if hits:
        out.append(f"mentions blocked term(s) {', '.join(map(repr, hits))}")
    return out


def main() -> int:
    staged = "--staged" in sys.argv[1:]
    terms = blocked_terms()
    bad = {}
    for f in files(staged):
        try:
            data = blob(f, staged)
        except (OSError, subprocess.CalledProcessError):
            continue  # deleted in the working tree; nothing to check
        found = problems(f, data, terms)
        if found:
            bad[f] = found
    if not bad:
        return 0
    print("Project data or project-specific content in flashtopic (a public library):", file=sys.stderr)
    for f, why in sorted(bad.items()):
        print(f"  {f}: {'; '.join(why)}", file=sys.stderr)
    print("Keep corpora, answers, labels, caches and project scripts in the project's own repository.",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
