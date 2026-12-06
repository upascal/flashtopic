"""``flashtopic skill``: list and install the agent skills that ship with this version.

The skills live in ``flashtopic/skills/<name>/`` as package data. Installing copies them into a
project (``.claude/skills/`` by default), so the recipe an agent reads matches the CLI it runs.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from flashtopic.cli.vocab import FAILURE, USAGE, CliError, Out, _examples

SKILLS_DIR = Path(__file__).resolve().parents[1] / "skills"
DEFAULT_DEST = Path(".claude") / "skills"
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def packaged() -> dict[str, Path]:
    """{name: folder} of the skills shipped with this version."""
    if not SKILLS_DIR.is_dir():
        return {}
    return {d.name: d for d in sorted(SKILLS_DIR.iterdir())
            if d.is_dir() and _NAME.match(d.name) and (d / "SKILL.md").is_file()}


def _description(skill_md: Path) -> str:
    text = skill_md.read_text(encoding="utf-8")
    m = re.search(r"^description:\s*(.+)$", text.split("\n---", 1)[0], re.M)
    return m.group(1).strip() if m else ""


def _files(folder: Path) -> list[Path]:
    return sorted(f for f in folder.rglob("*") if f.is_file() and "__pycache__" not in f.parts)


def _select(names: list[str]) -> dict[str, Path]:
    from flashtopic.vocab.project import suggest

    have = packaged()
    if not have:
        raise CliError("NO_SKILLS", f"no skills found in {SKILLS_DIR}; the install looks incomplete",
                       hint="pip install --force-reinstall flashtopic")
    for n in names:
        if n not in have:
            raise CliError("UNKNOWN_SKILL", f"no skill {n!r}{suggest(n, have)}; skills: {', '.join(have)}",
                           exit=USAGE, hint="flashtopic skill list")
    return {n: have[n] for n in names} if names else have


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def cmd_list(args, out: Out) -> int:
    rows = [{"name": n, "description": _description(d / "SKILL.md"), "files": len(_files(d))}
            for n, d in packaged().items()]
    out.result({"skills": rows}, lambda d: "\n".join(f"{r['name']}: {r['description']}" for r in d["skills"]))
    return 0


def cmd_install(args, out: Out) -> int:
    skills = _select(args.names)
    dest = Path(args.dest)
    if dest.exists() and not dest.is_dir():
        raise CliError("BAD_DEST", f"{dest} exists and is not a folder", exit=USAGE, hint="pass another --dest")
    results, blocked = [], []
    for name, src in skills.items():
        target = dest / name
        # every file must land inside dest/name, even when a folder on the way is a link
        if not _inside(target, dest):
            raise CliError("UNSAFE_PATH", f"{target} leads outside {dest} (a link?); not installing", hint=None)
        plan = []
        for f in _files(src):
            to = target / f.relative_to(src)
            if not _inside(to, target):
                raise CliError("UNSAFE_PATH", f"{to} leads outside {target} (a link?); not installing", hint=None)
            data = f.read_bytes()
            state = "new" if not to.exists() else "same" if to.is_file() and to.read_bytes() == data else "changed"
            plan.append((to, data, state))
        states = {s for _, _, s in plan}
        if states == {"same"}:
            status = "up_to_date"
        elif "changed" in states and not args.force:
            status = "blocked"
            blocked.append(name)
        else:
            status = "dry_run" if args.dry_run else "installed"
            if not args.dry_run:
                for to, data, s in plan:
                    if s != "same":
                        to.parent.mkdir(parents=True, exist_ok=True)
                        to.write_bytes(data)
        results.append({"name": name, "status": status, "path": str(target),
                        "changed": [str(t) for t, _, s in plan if s == "changed"],
                        "new": [str(t) for t, _, s in plan if s == "new"]})
    out.result({"dest": str(dest), "skills": results}, lambda d: "\n".join(
        f"{r['name']}: {r['status'].replace('_', ' ')} → {r['path']}" for r in d["skills"]))
    if blocked:
        raise CliError("LOCAL_CHANGES", f"{', '.join(blocked)}: the installed copy differs from this version's; "
                       "left as it is", exit=FAILURE,
                       hint=f"flashtopic skill install {' '.join(blocked)} --dest {dest} --force   # overwrites local edits")
    return 0


def add_parser(sub) -> None:
    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group("output")
    g.add_argument("--json", action="store_true", help="print the result as one JSON object on stdout")
    g.add_argument("-q", "--quiet", action="store_true", help="errors only on stderr")
    g.add_argument("--debug", action="store_true", help="show tracebacks for unexpected errors")
    g.add_argument("--no-input", action="store_true", help="never prompt (nothing here prompts)")
    g.add_argument("--agent", action="store_true", help="agent mode: --no-input --json (also FLASHTOPIC_AGENT=1)")

    s = sub.add_parser("skill", help="agent skills for this version: list, install",
                       description="Agent skills that ship with flashtopic: the workflow order, gates and fix loop "
                                   "that --help can't hold. Install them into a project so they match this version.",
                       epilog=_examples("flashtopic skill list", "flashtopic skill install",
                                        "flashtopic skill install flashtopic-vocab --dest ~/.claude/skills"),
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    from flashtopic.cli.vocab import Parser

    verbs = s.add_subparsers(dest="verb", metavar="VERB", parser_class=Parser)
    verbs.required = True
    p = verbs.add_parser("list", help="the skills in this version (read-only)", parents=[common],
                         description="Name and description of each packaged skill.",
                         epilog=_examples("flashtopic skill list", "flashtopic skill list --json"),
                         formatter_class=argparse.RawDescriptionHelpFormatter)
    p.set_defaults(func=cmd_list)
    p = verbs.add_parser("install", help="copy skills into a project's .claude/skills", parents=[common],
                         description="Copy the packaged skills into DEST/<name>/. Unchanged copies are left alone; "
                                     "a copy with local edits is not overwritten without --force.",
                         epilog=_examples("flashtopic skill install", "flashtopic skill install --dry-run --json",
                                          "flashtopic skill install flashtopic-vocab-fix --force"),
                         formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", metavar="NAME", help="skills to install (default: all)")
    p.add_argument("--dest", default=str(DEFAULT_DEST), metavar="DIR",
                   help=f"folder to install into (default: {DEFAULT_DEST})")
    p.add_argument("-n", "--dry-run", action="store_true", help="show what would be written; write nothing")
    p.add_argument("-f", "--force", action="store_true", help="overwrite installed copies that have local edits")
    p.set_defaults(func=cmd_install)
