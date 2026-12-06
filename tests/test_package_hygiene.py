"""flashtopic is a generic package: no project, corpus or machine-specific content in it.

Project runners, their configs, filled-in prompts and run outputs belong in the project's repository,
which calls flashtopic as a library. Generic prompt templates and neutral examples are fine.
The package never names the projects that use it, so their terms aren't listed here: they come
from the local, git-ignored ``.blocked-terms`` file or ``BLOCKED_TERMS`` (see
scripts/check_no_project_data.py). Without either, only local paths are checked.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_no_project_data", ROOT / "scripts" / "check_no_project_data.py")
_guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_guard)
BLOCKED_TERMS = _guard.blocked_terms(ROOT)
_terms = "|".join(re.escape(t) for t in BLOCKED_TERMS)
PATTERN = re.compile((rf"\b({_terms})\b|" if _terms else "") + r"/Users/|/home/\w+|C:\\\\Users", re.I)
CHECKED = ["src", "examples", "tests", "README.md", "scripts"]
SELF = Path(__file__).resolve()
DEV_TOOLS = {"check_no_project_data.py"}  # the pre-commit / CI data guard


def _files():
    for c in CHECKED:
        p = ROOT / c
        files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()] if p.exists() else []
        for f in files:
            if f.resolve() != SELF and f.suffix in {".py", ".md", ".html", ".yaml", ".yml", ".txt", ".toml", ".sh"}:
                yield f


@pytest.mark.parametrize("path", sorted(_files()), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_blocked_terms_or_local_paths(path):
    hits = [(i + 1, m.group(0)) for i, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines())
            for m in PATTERN.finditer(line)]
    assert not hits, f"project-specific or local content in {path.relative_to(ROOT)}: {hits[:5]}"


def test_scripts_are_dev_tooling_only():
    scripts = ROOT / "scripts"
    found = sorted(p.name for p in scripts.glob("*.py") if p.name not in DEV_TOOLS) if scripts.exists() else []
    assert not found, f"project runners belong in the project's repository, not flashtopic/scripts: {found}"


def test_packaged_skills_are_scanned():
    skills = sorted((ROOT / "src" / "flashtopic" / "skills").glob("*/SKILL.md"))
    assert skills, "the packaged agent skills are missing"
    scanned = set(_files())
    assert all(s in scanned for s in skills), "the hygiene scan must cover the packaged skills"
