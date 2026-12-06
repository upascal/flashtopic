"""A vocab project: ``flashtopic.yaml``, each run's state, its gates, costs and history.

The project file lives in the project's folder. ``defaults`` holds settings every run shares, ``runs``
names each run's answers and output folder (and may override any default), and ``site`` lists
the runs a page shows::

    defaults:
      fields: {id: doc_idx, text: text, group: model, prompt: prompt}
      corpus_topic: 'AI models'' answers to "{prompt}"'
      sweep: {model: anthropic/claude-haiku-5.5, roles: [supporter, critic, other]}
      plan: {model: anthropic/claude-sonnet-5.5}
      key_env: OPENROUTER_API_KEY     # the NAME of the variable; the key itself stays in .env
      budget: 10.00                   # USD per run, summed over its cost ledger
    runs:
      breakfast: {data: data/breakfast/docs.jsonl, out: out/breakfast}
    site: {title: Breakfast answers, runs: [breakfast], out: out/site}

Settings resolve in this order, first wins: ``overrides`` (the CLI's flags), ``FLASHTOPIC_*``
environment variables (``FLASHTOPIC_BUDGET=5``, ``FLASHTOPIC_SWEEP__MODEL=...``; ``__`` nests),
the run's own entry, ``defaults``, then :data:`DEFAULTS`. Relative paths are relative to the
project file. Nothing here calls an LLM or imports the pipeline, so it is cheap to load.

Per run, in its ``out`` folder:

* ``state.json`` — per stage, when it finished, the hash of its inputs and its cost; and per
  gate, the hash of what was approved. A stage whose inputs changed since is *stale*; inputs
  chain (the build's include the plan's), so an upstream change marks everything after it.
* ``costs.jsonl`` — one line per paid step; :meth:`Project.check_budget` sums it.
* ``.history/<n>/`` — the build outputs as they were before each rebuild, for ``diff``.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

CONFIG_NAME = "flashtopic.yaml"
ENV_PREFIX = "FLASHTOPIC_"
ENV_RESERVED = {"FLASHTOPIC_CONFIG", "FLASHTOPIC_AGENT"}  # read by the CLI, not settings

DEFAULTS: dict[str, Any] = {
    "fields": {"id": "doc_idx", "text": "text", "group": "model", "prompt": "prompt", "time": None},
    "corpus_topic": "",
    "sweep": {"model": None, "roles": [], "per_group": 40, "tag_top": 2000},
    "tables": {"per_group": 100, "min_answers": 0, "min_docs": 5},
    "plan": {"model": None, "provider": None, "question": ""},
    "families": [],
    "curation": None,
    "concepts": None,
    "judge": {"backend": "api", "model": None, "per_label": 20},
    "key_env": "OPENROUTER_API_KEY",
    "budget": None,
    "check": {"fail_on": ["must_match", "must_not_match"], "min_precision": 0.8},
}
RUN_KEYS = {"data", "out"}
SITE_KEYS = {"title", "intro", "runs", "out"}
PATH_KEYS = ("curation", "concepts")  # settings that name a file

STAGES = ("curate", "sweep", "plan", "build", "judge")
PAID = {"sweep", "plan", "judge"}
GATES = {"plan": ("plan.yaml",), "tables": ("vocab.yaml", "kw_tables.csv")}
# The plan gate approves the plan's design: its axes, what they cover, the 'same' groups. The
# axes' hand-written ``regex:`` entries are left out, because the fix loop edits them between
# builds; their effect is in vocab.yaml, which the tables gate approves (and `diff` shows).
# (A plan alone can't tell a new label from a fix to a drafted one, so new labels show up there:
# `diff` lists them as added.)
BUILD_OUTPUTS = ("vocab.yaml", "kw_tables.csv", "audit.csv")


class ConfigError(ValueError):
    """The project file is missing or wrong. ``problems`` lists every one found."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


class GateError(RuntimeError):
    """A gate is not approved, changed since approval, or the confirmation was wrong."""

    def __init__(self, message: str, *, run: str, gate: str, hash8: str | None = None):
        super().__init__(message)
        self.run, self.gate, self.hash8 = run, gate, hash8


class BudgetError(RuntimeError):
    """A paid step would take a run past its budget."""

    def __init__(self, message: str, *, spent: float, estimate: float, budget: float):
        super().__init__(message)
        self.spent, self.estimate, self.budget = spent, estimate, budget


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def suggest(name: str, choices: Iterable[str]) -> str:
    """' (did you mean x?)' for the closest choice, or ''."""
    close = difflib.get_close_matches(name, list(choices), n=1)
    return f" (did you mean {close[0]!r}?)" if close else ""


def _deep_merge(base: dict, over: Mapping) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, Mapping) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _set_dotted(d: dict, dotted: str, value: Any) -> None:
    *parents, last = dotted.split(".")
    for p in parents:
        d = d.setdefault(p, {})
    d[last] = value


def _env_settings(env: Mapping[str, str], ignored: list | None = None) -> dict:
    """``FLASHTOPIC_SWEEP__MODEL=x`` → {'sweep': {'model': 'x'}}; values are read as YAML scalars.
    A name without ``__`` that is no top-level setting belongs to some other tool
    (``FLASHTOPIC_SRC``, say) and is skipped; a nested one is always ours, so a typo in it is
    reported. Skipped names go into ``ignored``, for a warning."""
    out: dict = {}
    for k, v in env.items():
        if k.startswith(ENV_PREFIX) and k not in ENV_RESERVED:
            name = k[len(ENV_PREFIX):]
            if "__" not in name and name.lower() not in DEFAULTS:
                if ignored is not None:
                    ignored.append(k)
                continue
            _set_dotted(out, k[len(ENV_PREFIX):].lower().replace("__", "."), yaml.safe_load(v) if v != "" else None)
    return out


def _hash(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True, default=str).encode())
        h.update(b"\0")
    return h.hexdigest()


def _plan_design_hash(path: Path) -> str | None:
    """Hash of plan.yaml without the axes' ``regex:`` entries (see :data:`GATES`). A file that
    does not parse is hashed as it is, so it can't be approved as some other plan."""
    if not path.exists():
        return None
    try:
        d = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        return _file_hash(path)
    if not isinstance(d, dict):
        return _file_hash(path)
    d = copy.deepcopy(d)
    for a in d.get("axes") or []:
        if isinstance(a, dict):
            a.pop("regex", None)
    return _hash("plan-design", d)


def _file_hash(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to a temp file beside ``path``, then rename it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("flashtopic")
    except PackageNotFoundError:
        return "unknown"


def find_config(explicit: str | Path | None = None, *, env: Mapping[str, str] | None = None,
                cwd: str | Path | None = None) -> Path | None:
    """The project file: ``explicit``, else ``$FLASHTOPIC_CONFIG``, else ``flashtopic.yaml`` in
    ``cwd`` or the nearest parent that has one. None if there is none."""
    env = os.environ if env is None else env
    if explicit:
        return Path(explicit)
    if env.get("FLASHTOPIC_CONFIG"):
        return Path(env["FLASHTOPIC_CONFIG"])
    here = Path(cwd or Path.cwd()).resolve()
    for d in (here, *here.parents):
        if (d / CONFIG_NAME).exists():
            return d / CONFIG_NAME
    return None


# --------------------------------------------------------------------------- #
# the project
# --------------------------------------------------------------------------- #
@dataclass
class Run:
    """One run's effective settings (defaults, its own entry, env and flags merged)."""

    name: str
    data: Path
    out: Path
    settings: dict

    @property
    def dataset(self) -> Path:
        """The answers the stages read: the curated ``dataset.jsonl`` when curation is set."""
        return self.out / "dataset.jsonl" if self.settings.get("curation") else self.data

    @property
    def budget(self) -> float | None:
        b = self.settings.get("budget")
        return None if b is None else float(b)


class Project:
    """A loaded, validated ``flashtopic.yaml``. Use :func:`load_project`."""

    def __init__(self, path: Path, raw: dict, *, overrides: Mapping[str, Any] | None = None,
                 env: Mapping[str, str] | None = None):
        self.path, self.root, self.raw = path, path.parent, raw
        self.ignored_env: list[str] = []  # FLASHTOPIC_* names that are no setting (another tool's, or a typo)
        self._env = _env_settings(os.environ if env is None else env, self.ignored_env)
        self._flags: dict = {}
        for k, v in (overrides or {}).items():
            _set_dotted(self._flags, k, v)
        self.runs: dict[str, Run] = {}
        problems = self._validate()
        if problems:
            raise ConfigError(problems)

    # ---- config ---------------------------------------------------------- #
    def _abs(self, p: str | Path) -> Path:
        p = Path(p).expanduser()
        return p if p.is_absolute() else (self.root / p)

    def _settings(self, entry: Mapping) -> dict:
        s = _deep_merge(DEFAULTS, self.raw.get("defaults") or {})
        s = _deep_merge(s, {k: v for k, v in entry.items() if k not in RUN_KEYS})
        s = _deep_merge(_deep_merge(s, self._env), self._flags)
        for k in PATH_KEYS:
            if s.get(k):
                s[k] = str(self._abs(s[k]))
        return s

    def _validate(self) -> list[str]:
        p: list[str] = []
        raw = self.raw
        for k in raw:
            if k not in {"defaults", "runs", "site"}:
                p.append(f"unknown top-level key {k!r}{suggest(k, ['defaults', 'runs', 'site'])}")
        for where, block in [("defaults", raw.get("defaults") or {}), ("environment", self._env), ("flags", self._flags)]:
            p += _unknown_keys(block, DEFAULTS, where)
        runs = raw.get("runs")
        if not isinstance(runs, Mapping) or not runs:
            p.append("'runs' must name at least one run, e.g. runs: {main: {data: docs.jsonl, out: out/main}}")
            runs = {}
        for name, entry in runs.items():
            if not isinstance(entry, Mapping):
                p.append(f"runs.{name} must be a mapping with 'data' and 'out'")
                continue
            for k in sorted(RUN_KEYS - set(entry)):
                p.append(f"runs.{name} has no {k!r}")
            p += _unknown_keys({k: v for k, v in entry.items() if k not in RUN_KEYS}, DEFAULTS, f"runs.{name}")
            if not RUN_KEYS <= set(entry):
                continue
            s = self._settings(entry)
            run = Run(str(name), self._abs(entry["data"]), self._abs(entry["out"]), s)
            if not run.data.exists():
                p.append(f"runs.{name}.data: {run.data} does not exist")
            p += [f"runs.{name}: {m}" for m in _check_settings(s)]
            self.runs[str(name)] = run
        site = raw.get("site")
        if site is not None:
            if not isinstance(site, Mapping):
                p.append("'site' must be a mapping")
            else:
                p += [f"unknown key site.{k}{suggest(k, SITE_KEYS)}" for k in site if k not in SITE_KEYS]
                for r in site.get("runs") or []:
                    if r not in runs:
                        p.append(f"site.runs: no run {r!r}{suggest(str(r), runs)}")
        return p

    def select(self, names: Iterable[str] = ()) -> list[Run]:
        """The named runs in the order given, or every run. Unknown names raise ConfigError."""
        names = list(names)
        if not names:
            return list(self.runs.values())
        bad = [f"no run {n!r}{suggest(n, self.runs)}; runs: {', '.join(self.runs)}" for n in names if n not in self.runs]
        if bad:
            raise ConfigError(bad)
        return [self.runs[n] for n in names]

    def effective(self, run: Run) -> dict:
        """The settings a run uses after precedence, with its data and out paths."""
        return {"run": run.name, "data": str(run.data), "out": str(run.out), **run.settings}

    def require(self, run: Run, stage: str, env: Mapping[str, str] | None = None) -> None:
        """Check what ``stage`` needs before it starts: a model and an API key for paid stages."""
        env = os.environ if env is None else env
        s, p = run.settings, []
        need = {"sweep": ["sweep.model"], "plan": ["plan.model"], "judge": ["judge.model"] if s["judge"]["backend"] == "api" else []}
        for dotted in need.get(stage, []):
            sec, key = dotted.split(".")
            if not s[sec].get(key):
                p.append(f"runs.{run.name}: {dotted} is not set (set it in defaults or FLASHTOPIC_{sec.upper()}__{key.upper()})")
        if stage in PAID and not (stage == "judge" and s["judge"]["backend"] != "api"):
            if not (env.get(s["key_env"]) or "").strip():
                p.append(f"{s['key_env']} is not set (put it in .env; key_env names the variable)")
        if stage in ("sweep", "plan", "build") and not run.dataset.exists():
            p.append(f"runs.{run.name}: {run.dataset} does not exist" + (" (run curate first)" if s.get("curation") else ""))
        if p:
            raise ConfigError(p)

    # ---- state ----------------------------------------------------------- #
    def _state_path(self, run: Run) -> Path:
        return run.out / "state.json"

    def state(self, run: Run) -> dict:
        p = self._state_path(run)
        st = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        st.setdefault("stages", {})
        st.setdefault("approved", {})
        return st

    def _save_state(self, run: Run, st: dict) -> None:
        atomic_write(self._state_path(run), json.dumps(st, indent=2, sort_keys=True) + "\n")

    def inputs_hash(self, run: Run, stage: str) -> str:
        """Hash of everything ``stage`` reads. Each stage includes the one before it, so a change
        upstream changes every hash after it."""
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}{suggest(stage, STAGES)}")
        s, ver = run.settings, _version()
        if stage == "curate":
            return _hash(ver, _file_hash(run.data), s["fields"], s.get("curation"),
                         _file_hash(Path(s["curation"])) if s.get("curation") else None,
                         s["tables"]["per_group"])  # the default first_n
        up = self.inputs_hash(run, STAGES[STAGES.index(stage) - 1]) if stage != "sweep" or s.get("curation") else None
        if stage == "sweep":
            return _hash(ver, up, _file_hash(run.dataset), s["fields"], s["corpus_topic"], s["sweep"], s["tables"])
        if stage == "plan":
            return _hash(ver, up, s["plan"], s["families"])
        if stage == "build":
            concepts = Path(s["concepts"]) if s.get("concepts") else None
            return _hash(ver, up, _file_hash(run.out / "plan.yaml"), s["tables"], s["families"],
                         _file_hash(concepts) if concepts else None,
                         s["judge"]["per_label"])  # the size of precision_sample.csv
        return _hash(ver, up, _file_hash(run.out / "vocab.yaml"), s["judge"], s["corpus_topic"])

    def mark_done(self, run: Run, stage: str, *, cost: float = 0.0) -> None:
        """Record that ``stage`` finished with the current inputs (call after it succeeds)."""
        st = self.state(run)
        st["stages"][stage] = {"done_at": _now(), "inputs_hash": self.inputs_hash(run, stage), "cost": round(cost, 6)}
        self._save_state(run, st)

    def stage_status(self, run: Run, stage: str) -> str:
        """'done', 'stale' (inputs changed since) or 'missing'."""
        rec = self.state(run)["stages"].get(stage)
        if not rec:
            return "missing"
        return "done" if rec.get("inputs_hash") == self.inputs_hash(run, stage) else "stale"

    def up_to_date(self, run: Run, stage: str) -> bool:
        return self.stage_status(run, stage) == "done"

    # ---- gates ----------------------------------------------------------- #
    def gate_hash(self, run: Run, gate: str) -> str | None:
        """Hash of what ``gate`` approves (the plan file; the vocabulary and tables). None if absent."""
        if gate not in GATES:
            raise ValueError(f"unknown gate {gate!r}{suggest(gate, GATES)}")
        if gate == "plan":
            return _plan_design_hash(run.out / "plan.yaml")
        parts = [_file_hash(run.out / f) for f in GATES[gate]]
        return None if any(x is None for x in parts) else _hash(*parts)

    def gate_status(self, run: Run, gate: str) -> tuple[str, str | None]:
        """('approved' | 'changed' | 'unapproved' | 'missing', current hash8 or None)."""
        h = self.gate_hash(run, gate)
        if h is None:
            return "missing", None
        ok = self.state(run)["approved"].get(gate)
        status = "unapproved" if not ok else "approved" if ok == h else "changed"
        return status, h[:8]

    def approve(self, run: Run, gate: str, confirm: str) -> str:
        """Approve ``gate`` if ``confirm`` is the hash8 :meth:`gate_status` shows now. A hash
        taken before an edit no longer matches, so approval is always of what is there."""
        status, h8 = self.gate_status(run, gate)
        if h8 is None:
            raise GateError(f"{run.name}: nothing to approve for {gate!r} yet", run=run.name, gate=gate)
        if (confirm or "").strip().lower() != h8:
            raise GateError(f"{run.name}: --confirm {confirm!r} does not match the {gate} as it is now ({h8}); "
                            f"check `flashtopic vocab status {run.name}` and look again before approving",
                            run=run.name, gate=gate, hash8=h8)
        st = self.state(run)
        st["approved"][gate] = self.gate_hash(run, gate)
        self._save_state(run, st)
        return h8

    def require_approved(self, run: Run, gate: str) -> None:
        status, h8 = self.gate_status(run, gate)
        if status != "approved":
            why = {"missing": "does not exist yet", "unapproved": "is not approved",
                   "changed": "changed since it was approved"}[status]
            raise GateError(f"{run.name}: the {gate} {why}" + (f" (now {h8})" if h8 else ""),
                            run=run.name, gate=gate, hash8=h8)

    # ---- costs ----------------------------------------------------------- #
    def record_cost(self, run: Run, stage: str, cost: float, **extra: Any) -> None:
        if not cost:
            return
        run.out.mkdir(parents=True, exist_ok=True)
        with open(run.out / "costs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": _now(), "run": run.name, "stage": stage, "cost": round(cost, 6), **extra}) + "\n")

    def spent(self, run: Run) -> float:
        p = run.out / "costs.jsonl"
        if not p.exists():
            return 0.0
        return round(sum(json.loads(line).get("cost", 0.0) for line in p.read_text(encoding="utf-8").splitlines()
                         if line.strip()), 6)

    def check_budget(self, run: Run, estimate: float, *, budget: float | None = None) -> None:
        """Raise :class:`BudgetError` if spending ``estimate`` more would pass the run's budget
        (``budget`` overrides it). No budget set means no limit."""
        b = run.budget if budget is None else float(budget)
        if b is None:
            return
        spent = self.spent(run)
        if spent + estimate > b + 1e-9:
            raise BudgetError(f"{run.name}: ${spent:.2f} spent + ${estimate:.2f} estimated would pass the "
                              f"${b:.2f} budget", spent=spent, estimate=estimate, budget=b)

    # ---- history --------------------------------------------------------- #
    def history(self, run: Run) -> list[Path]:
        d = run.out / ".history"
        return sorted((p for p in d.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name)) \
            if d.exists() else []

    def snapshot(self, run: Run) -> Path | None:
        """Copy the current build outputs into ``.history/<n>/`` before a rebuild. None if there
        is nothing built yet."""
        present = [f for f in BUILD_OUTPUTS if (run.out / f).exists()]
        if not present:
            return None
        hist = self.history(run)
        dest = run.out / ".history" / str(int(hist[-1].name) + 1 if hist else 1)
        dest.mkdir(parents=True)
        for f in present:
            shutil.copy2(run.out / f, dest / f)
        return dest

    # ---- status ---------------------------------------------------------- #
    def status(self, run: Run) -> dict:
        """Stages, gates, cost and the next command for one run."""
        st = self.state(run)
        stages = {}
        for stage in STAGES:
            if stage == "curate" and not run.settings.get("curation"):
                continue
            rec = st["stages"].get(stage, {})
            stages[stage] = {"status": self.stage_status(run, stage), "done_at": rec.get("done_at"),
                             "cost": rec.get("cost", 0.0)}
            if stage == "plan" and stages[stage]["status"] != "done":
                # an existing plan.yaml with its 'same' groups is reused: `vocab plan` makes no LLM call
                stages[stage]["free"] = _plan_complete(run.out / "plan.yaml")
        gates = {}
        for g in GATES:
            s, h8 = self.gate_status(run, g)
            gates[g] = {"status": s, "hash8": h8}
        return {"run": run.name, "stages": stages, "gates": gates, "spent": self.spent(run),
                "budget": run.budget, "next": self._next(run, stages, gates)}

    def _next(self, run: Run, stages: dict, gates: dict) -> str | None:
        """The next command to run, or None when the run is finished."""
        cmd = f"flashtopic vocab {{}} {run.name}"
        for stage in ("curate", "sweep", "plan"):
            if stage in stages and stages[stage]["status"] != "done":
                return cmd.format(stage)
        if gates["plan"]["status"] != "approved":
            return f"flashtopic vocab approve plan {run.name} --confirm {gates['plan']['hash8']}"
        if stages["build"]["status"] != "done":
            return cmd.format("build")
        if stages["judge"]["status"] != "done":
            return cmd.format("judge")
        if gates["tables"]["status"] != "approved":
            return f"flashtopic vocab approve tables {run.name} --confirm {gates['tables']['hash8']}"
        return None


def _plan_complete(path: Path) -> bool:
    """True if ``path`` is a plan that ``run_plan`` would reuse without an LLM call: it exists,
    parses, and has its 'same' groups (an empty list counts; a missing key doesn't)."""
    import yaml

    try:
        d = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(d, dict) and bool(d.get("axes")) and d.get("same") is not None


def _unknown_keys(block: Mapping, schema: Mapping, where: str) -> list[str]:
    out = []
    for k, v in block.items():
        if k not in schema:
            out.append(f"unknown key {where}.{k}{suggest(k, schema)}")
        elif isinstance(schema[k], dict) and isinstance(v, Mapping):
            out += _unknown_keys(v, schema[k], f"{where}.{k}")
    return out


_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _check_settings(s: Mapping) -> list[str]:
    bad = [k for k, v in DEFAULTS.items() if isinstance(v, dict) and not isinstance(s.get(k), Mapping)]
    if bad:  # the checks below read inside these sections
        return [f"{k} must be a mapping, not {s.get(k)!r}" for k in bad]
    p = []
    if s.get("budget") is not None:
        try:
            if float(s["budget"]) < 0:
                p.append("budget must be >= 0")
        except (TypeError, ValueError):
            p.append(f"budget must be a number of US dollars, not {s['budget']!r}")
    key_env = s.get("key_env")
    if not isinstance(key_env, str) or not _ENV_NAME.match(key_env):
        p.append("key_env must be the NAME of an environment variable (the key itself stays in .env)"
                 + (", not a key" if isinstance(key_env, str) and key_env.startswith("sk-") else ""))
    if s["judge"].get("backend") not in ("api", "claude-cli"):
        p.append(f"judge.backend must be 'api' or 'claude-cli', not {s['judge'].get('backend')!r}")
    for k in ("per_group", "tag_top"):
        if not isinstance(s["sweep"].get(k), int) or s["sweep"][k] < 1:
            p.append(f"sweep.{k} must be a positive whole number")
    if not isinstance(s["check"].get("fail_on"), list):
        p.append("check.fail_on must be a list of audit kinds")
    for k in PATH_KEYS:
        if s.get(k) and not Path(s[k]).exists():
            p.append(f"{k}: {s[k]} does not exist")
    fam = s.get("families") or []
    if not all(isinstance(f, (list, tuple)) and len(f) == 2 for f in fam):
        p.append("families must be a list of [prefix, label] pairs")
    return p


def load_project(path: str | Path | None = None, *, overrides: Mapping[str, Any] | None = None,
                 env: Mapping[str, str] | None = None, cwd: str | Path | None = None,
                 dotenv: bool = True) -> Project:
    """Find, read and validate the project file (see :func:`find_config`). ``overrides`` maps
    dotted settings (``"budget"``, ``"sweep.model"``) to values and wins over everything.
    Loads ``.env`` from the working directory upward first, unless ``dotenv=False``. Raises
    :class:`ConfigError` listing every problem."""
    if dotenv and env is None:
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(usecwd=True))
    found = find_config(path, env=env, cwd=cwd)
    if found is None:
        raise ConfigError([f"no {CONFIG_NAME} here or in a parent folder; pass --config, set FLASHTOPIC_CONFIG, "
                           f"or create one with `flashtopic vocab init`"])
    if not found.exists():
        raise ConfigError([f"{found} does not exist"])
    try:
        raw = yaml.safe_load(found.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError([f"{found} is not valid YAML: {e}"]) from e
    if not isinstance(raw, dict):
        raise ConfigError([f"{found} must be a mapping with 'defaults', 'runs' and 'site'"])
    return Project(found.resolve(), raw, overrides=overrides, env=env)
