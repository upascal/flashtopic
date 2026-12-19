"""``flashtopic vocab``: keyword tables from a project folder's ``flashtopic.yaml``.

Thin commands over :mod:`flashtopic.vocab.project` (config, state, gates, budget) and
:func:`flashtopic.vocab.run_plan`. stdout carries only the result (a summary, or JSON with
``--json``); progress, warnings and errors go to stderr. Heavy imports happen inside the
commands, so ``--help`` stays fast.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import shutil
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# --------------------------------------------------------------------------- #
# exit codes and errors
# --------------------------------------------------------------------------- #
OK, FAILURE, USAGE, GATE, CHECK, BUDGET, RETRY, CONFIG = 0, 1, 2, 3, 4, 5, 75, 78

EXIT_CODES_HELP = """\
Exit codes (flashtopic vocab):

  0   ok, including "up to date, nothing to do"
  1   runtime failure (the message says what failed)
  2   usage error, or a paid step with no TTY and no --yes (the message names the flag)
  3   gate not approved: the plan or the tables are unapproved, missing, or changed
      since approval (`flashtopic vocab status` shows the hash to approve), or the
      vocabulary changed since its last release
  4   `check` found failures of a kind listed in check.fail_on, or a release file was
      edited or is broken (`flashtopic vocab releases` lists them; restore it from git)
  5   a paid step would pass the run's budget (raise it with --budget N)
  75  retryable: an LLM call hit a rate limit, timeout or network error; run it again
  78  bad config: flashtopic.yaml, a missing model or API key

With --json (or --agent), errors are one JSON object on stderr:
  {"error": {"code": "...", "message": "...", "retryable": false, "hint": "<command>"}}
"""


class CliError(Exception):
    """An expected failure: a stable ``code``, an exit status and a runnable ``hint``."""

    def __init__(self, code: str, message: str, *, exit: int = FAILURE, hint: str | None = None,
                 retryable: bool = False, details: Any = None):
        super().__init__(message)
        self.code, self.message, self.exit = code, message, exit
        self.hint, self.retryable, self.details = hint, retryable, details


_CONTROL = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|[\x00-\x08\x0b-\x1f\x7f]")


def clean(x: Any) -> Any:
    """Strip ANSI escapes and control characters from text that came from answers or files.
    Answer text is data written by models: shown, never acted on."""
    if isinstance(x, str):
        return _CONTROL.sub("", x)
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


# --------------------------------------------------------------------------- #
# output
# --------------------------------------------------------------------------- #
@dataclass
class Out:
    json: bool = False
    quiet: bool = False
    verbose: bool = False
    debug: bool = False
    no_input: bool = False

    def log(self, msg: str = "") -> None:
        """Progress and notes: stderr, silenced by --quiet."""
        if not self.quiet:
            print(msg, file=sys.stderr, flush=True)

    def warn(self, msg: str) -> None:
        print(f"warning: {msg}", file=sys.stderr, flush=True)

    def result(self, data: dict, human: Callable[[dict], str] | None = None) -> None:
        """The command's product on stdout: JSON with --json, else ``human(data)``."""
        data = clean(data)
        if self.json:
            print(json.dumps(data, ensure_ascii=False, default=str))
        elif human is not None:
            text = human(data)
            if text:
                print(text)

    @property
    def interactive(self) -> bool:
        return not self.no_input and sys.stdin.isatty() and sys.stderr.isatty()


def _truncated(out: Out, shown: int, total: int, what: str, more: str) -> None:
    if total > shown:
        out.log(f"showing {shown} of {total} {what}; {more}")


# --------------------------------------------------------------------------- #
# project, data and money helpers
# --------------------------------------------------------------------------- #
def _project(args, *, overrides: dict | None = None):
    from flashtopic.vocab.project import ConfigError, load_project

    try:
        project = load_project(args.config, overrides=overrides)
    except ConfigError as e:
        raise CliError("BAD_CONFIG", "flashtopic.yaml has problems:\n  " + "\n  ".join(e.problems),
                       exit=CONFIG, details=e.problems,
                       hint="flashtopic vocab init" if "no flashtopic.yaml" in str(e) else None) from e
    if project.ignored_env and not getattr(args, "quiet", False):
        print(f"warning: ignoring {', '.join(sorted(project.ignored_env))}: not a flashtopic setting (a typo, "
              "or another tool's variable)", file=sys.stderr)
    return project


def _runs(project, names):
    from flashtopic.vocab.project import ConfigError

    try:
        return project.select(names or [])
    except ConfigError as e:
        raise CliError("UNKNOWN_RUN", "; ".join(e.problems), exit=USAGE,
                       hint="flashtopic vocab status", details=list(project.runs)) from e


def _require(project, run, stage: str, *, out: Out | None = None, dry_run: bool = False) -> None:
    """What ``stage`` needs before it runs. A dry run spends nothing, so a missing model or key
    is only a warning then (the answers must still exist)."""
    from flashtopic.vocab.project import ConfigError

    try:
        project.require(run, stage)
    except ConfigError as e:
        if dry_run and out is not None and not any("does not exist" in p for p in e.problems):
            for p in e.problems:
                out.warn(f"{p} (needed to run it for real)")
            return
        raise CliError("NOT_READY" if any("does not exist" in p for p in e.problems) else "BAD_CONFIG",
                       "; ".join(e.problems), exit=FAILURE if "does not exist" in str(e) else CONFIG,
                       hint=f"flashtopic vocab curate {run.name}" if "run curate first" in str(e) else None) from e


def _need_done(project, run, stage: str, before: str) -> None:
    status = project.stage_status(run, stage)
    if status != "done":
        why = "has not run" if status == "missing" else "is out of date (its inputs changed)"
        raise CliError("NOT_READY", f"{run.name}: {_verb(run, stage)} {why}; {before} needs it",
                       hint=f"flashtopic vocab {_verb(run, stage)} {run.name}")


def _verb(run, stage: str) -> str:
    """The command that does ``stage``: with a vocabulary file, `count` makes the tables."""
    return "count" if stage == "build" and run.vocab_file else stage


def _gate(project, run, gate: str) -> None:
    from flashtopic.vocab.project import GateError

    try:
        project.require_approved(run, gate)
    except GateError as e:
        how = (f"; after review a person approves it with `flashtopic vocab approve {gate} {run.name} "
               f"--confirm {e.hash8}`" if e.hash8 else "")
        raise CliError("GATE_NOT_APPROVED", f"{e}{how}", exit=GATE, hint=f"flashtopic vocab status {run.name}",
                       details={"run": run.name, "gate": gate, "hash8": e.hash8}) from e


def _rows(run) -> list[dict]:
    """The run's answers with the configured fields renamed to doc_idx / model / text / prompt."""
    f = run.settings["fields"]
    rows = []
    with open(run.dataset, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({"doc_idx": r.get(f["id"], i), "model": r.get(f["group"], ""), "text": r.get(f["text"]) or "",
                         "prompt": r.get(f["prompt"], "") if f.get("prompt") else "", "_raw": r})
    if not rows:
        raise CliError("NO_ANSWERS", f"{run.name}: {run.dataset} has no answers")
    missing = [k for k in ("text", "group") if f.get(k) and f[k] not in rows[0]["_raw"]]
    if missing:
        raise CliError("BAD_CONFIG", f"{run.name}: fields.{missing[0]} is {f[missing[0]]!r}, but the answers have "
                       f"fields {sorted(rows[0]['_raw'])}", exit=CONFIG, hint=f"flashtopic vocab config {run.name}")
    return rows


def _inputs(run):
    from flashtopic.vocab.pipeline import per_model_sample

    rows = _rows(run)
    t, s = run.settings["tables"], run.settings["sweep"]
    texts, groups, sample = per_model_sample(rows, per_model=t["per_group"], sample_per_model=s["per_group"],
                                             min_answers=t["min_answers"])
    prompt = rows[0]["prompt"]
    return rows, texts, groups, sample, prompt


def _topic(run, prompt: str) -> str:
    topic = run.settings["corpus_topic"] or ""
    try:
        return topic.format(prompt=prompt)
    except (KeyError, IndexError):
        return topic


def _sweep_hash(run, prompt: str) -> str:
    from flashtopic.config import DEFAULT_ENTITY_CATEGORIES
    from flashtopic.vocab.sweep import prompt_hash, response_model, sweep_system_prompt

    roles = tuple(run.settings["sweep"]["roles"] or ())
    system = sweep_system_prompt(corpus_topic=_topic(run, prompt), categories=DEFAULT_ENTITY_CATEGORIES, roles=roles)
    return prompt_hash(system, response_model(DEFAULT_ENTITY_CATEGORIES, roles))


def _swept(run, sample, prompt):
    """Entities and tags the sweep stage cached, read without calling an LLM."""
    import pandas as pd

    from flashtopic.vocab.pipeline import TAG_COLS
    from flashtopic.vocab.sweep import load_cache

    cache, tags = run.out / "entities_raw.jsonl", run.out / "keyword_candidates.csv"
    if not cache.exists() or not tags.exists():
        raise CliError("NOT_READY", f"{run.name}: no sweep results in {run.out}", hint=f"flashtopic vocab sweep {run.name}")
    done = load_cache(cache, extractor=run.settings["sweep"]["model"], prompt=_sweep_hash(run, prompt))
    entities = {d: done[d] for d in sample if d in done}
    return entities, pd.read_csv(tags)[TAG_COLS]


def _llm(run) -> None:
    from flashtopic.llm import configure_llm

    configure_llm(api_key=os.environ[run.settings["key_env"]].strip())


def _extra_body(run) -> dict | None:
    prov = run.settings["plan"].get("provider")
    return {"provider": {"order": [prov], "allow_fallbacks": False}} if prov else None


def _price(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Estimated USD, or None when the model has no known price (never read that as free)."""
    from flashtopic import llm

    if model not in getattr(llm, "_PRICING", {}):
        return None
    return llm.estimate_cost_usd(model, input_tokens, output_tokens)


def _add(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a + b


def _fmt_usd(x: float | None) -> str:
    return "unknown (no price for this model)" if x is None else f"${x:.2f}"


def _spend(out: Out, args, project, run, estimate: float | None, what: str, command: str) -> None:
    """Gate a paid step: the budget (exit 5), then --yes, a TTY confirmation, or exit 2."""
    from flashtopic.vocab.project import BudgetError

    if estimate == 0:
        return
    if estimate is None and run.budget is not None and args.budget is None:
        raise CliError("UNKNOWN_PRICE", f"{run.name}: {what} has no price estimate (the model isn't priced), so the "
                       f"${run.budget:.2f} budget can't be checked; pass --budget to set the cap for this call",
                       exit=BUDGET, hint=f"{command} --budget {run.budget:g} --yes")
    try:
        project.check_budget(run, estimate or 0.0, budget=args.budget)
    except BudgetError as e:
        raise CliError("OVER_BUDGET", str(e), exit=BUDGET,
                       hint=f"{command} --budget {math.ceil((e.spent + e.estimate) * 1.2 + 0.5)}") from e
    if args.yes:
        return
    msg = f"{run.name}: {what} costs about {_fmt_usd(estimate)}"
    if not out.interactive:
        raise CliError("NEEDS_YES", f"{msg}; pass --yes to spend it (or --dry-run to see the estimate)",
                       exit=USAGE, hint=f"{command} --yes")
    print(f"{msg}. Spend it? [y/N] ", end="", file=sys.stderr, flush=True)
    if input().strip().lower() not in ("y", "yes"):
        raise CliError("DECLINED", f"{run.name}: {what} not run", exit=FAILURE)


def _llm_failure(run, stage: str, message: str) -> CliError:
    """Exit 75 only when the failure is marked transient (rate limit, network, timeout, 5xx);
    anything else (bad key, bad request, an answer that doesn't parse) fails the same way again."""
    from flashtopic.llm import is_transient

    retry = is_transient(message)
    return CliError("LLM_RETRYABLE" if retry else "LLM_FAILED", f"{run.name}: {stage} failed: {message[:300]}",
                    exit=RETRY if retry else FAILURE, retryable=retry, hint=f"flashtopic vocab {stage} {run.name}")


def _log_writer(out: Out) -> Callable[[str], None]:
    return lambda msg="": out.log(str(msg))


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
FIELD_GUESSES = {"id": ["doc_idx", "id", "doc_id", "response_id"], "text": ["text", "answer", "response", "content"],
                 "group": ["model", "group", "source"], "prompt": ["prompt", "question"],
                 "time": ["created_at", "created_on", "timestamp", "time"]}


def cmd_init(args, out: Out) -> int:
    import yaml

    path = Path(args.config or "flashtopic.yaml")
    if path.exists() and not args.force:
        raise CliError("EXISTS", f"{path} already exists; pass --force to overwrite it", hint="flashtopic vocab config")
    fields = {"id": "doc_idx", "text": "text", "group": "model", "prompt": "prompt"}
    if args.data:
        data = Path(args.data)
        if not data.exists():
            raise CliError("NO_DATA", f"--data {data} does not exist", exit=USAGE)
        first = next((json.loads(line) for line in open(data, encoding="utf-8") if line.strip()), {})
        for k, cands in FIELD_GUESSES.items():
            hit = next((c for c in cands if c in first), None)
            if hit:
                fields[k] = hit
            elif k in fields:
                out.warn(f"no field for {k} among {sorted(first)}; set fields.{k} by hand")
    run_name = args.run or "main"
    data_path = os.path.relpath(Path(args.data).resolve(), path.resolve().parent) if args.data else "data/docs.jsonl"
    cfg = {
        "defaults": {
            "fields": fields,
            "corpus_topic": "",
            "sweep": {"model": None, "roles": [], "per_group": 40},
            "tables": {"per_group": 100, "min_answers": 0},
            "vocab": "vocab/{run}.yaml",
            "releases": "releases",
            "plan": {"model": None, "question": ""},
            "key_env": "OPENROUTER_API_KEY",
            "budget": 5.0,
        },
        "table_sets": {run_name: {"data": data_path, "out": f"out/{run_name}"}},
    }
    text = ("# flashtopic vocab project: `flashtopic vocab status` shows what to run next.\n"
            "# Set sweep.model and plan.model (OpenRouter ids) before the paid steps.\n"
            + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    if not args.dry_run:
        from flashtopic.vocab.project import atomic_write

        atomic_write(path, text)
    out.result({"path": str(path), "written": not args.dry_run, "config": cfg},
               lambda d: text if args.dry_run else f"wrote {d['path']}; next: set sweep.model and plan.model, then "
                                                    f"flashtopic vocab status")
    return OK


def cmd_config(args, out: Out) -> int:
    import yaml

    project = _project(args)
    eff = [project.effective(r) for r in _runs(project, args.runs)]
    out.result({"config": str(project.path), "runs": eff},
               lambda d: f"# {d['config']}\n" + yaml.safe_dump(d["runs"], sort_keys=False, allow_unicode=True))
    return OK


def _status_text(d: dict) -> str:
    lines = []
    for r in d["runs"]:
        lines.append(f"{r['run']}:")
        for name, s in r["stages"].items():
            cost = f"  ${s['cost']:.3f}" if s.get("cost") else ""
            free = "  (plan.yaml exists: reused, $0)" if s.get("free") else ""
            lines.append(f"  {name:<8} {s['status']}{cost}{free}")
        for g, s in r["gates"].items():
            lines.append(f"  {g + ' gate':<12} {s['status']}" + (f" ({s['hash8']})" if s["hash8"] else ""))
        if rel := r.get("release"):
            lines.append(f"  vocab    {r['vocab']}" + ("" if rel["hash8"] else " (not drafted yet)"))
            lines.append("  release  " + {"missing": "none", "unreleased": f"none yet (vocabulary is {rel['hash8']})",
                                          "released": f"v{rel['version']} (vocabulary unchanged since)",
                                          "changed": f"v{rel['version']}; the vocabulary changed since ({rel['hash8']})",
                                          "broken": f"v{rel['version']} is not as released: {rel.get('problem')}",
                                          }[rel["status"]])
        budget = f" of ${r['budget']:.2f}" if r["budget"] is not None else ""
        lines.append(f"  spent    ${r['spent']:.2f}{budget}")
        lines.append(f"  next     {r['next'] or 'nothing: the run is complete'}")
    return "\n".join(lines)


def cmd_status(args, out: Out) -> int:
    project = _project(args)
    out.result({"runs": [project.status(r) for r in _runs(project, args.runs)]}, _status_text)
    return OK


def _rule_applies(rule: dict, run) -> bool:
    """A curation rule's `only:` names runs, by run name or output folder name; one name or a list."""
    only = rule.get("only")
    if only is None:
        return True
    names = [only] if isinstance(only, str) else only
    if not isinstance(names, list):
        raise CliError("BAD_CURATION", f"curation rule {rule.get('reason', rule)!r}: only must be a name or a list "
                       f"of names, not {only!r}", exit=CONFIG)
    return bool({run.name, run.out.name} & {str(x) for x in names})


def cmd_curate(args, out: Out) -> int:
    import pandas as pd
    import yaml

    from flashtopic.vocab.dataset import curate
    from flashtopic.vocab.project import atomic_write

    project = _project(args)
    results = []
    for run in _runs(project, args.runs):
        cur = run.settings.get("curation")
        if not cur:
            results.append({"run": run.name, "status": "skipped", "reason": "no curation file set"})
            continue
        if project.up_to_date(run, "curate") and not args.force:
            results.append({"run": run.name, "status": "up_to_date"})
            continue
        cfg = yaml.safe_load(Path(cur).read_text(encoding="utf-8")) or {}
        f = run.settings["fields"]
        df = pd.read_json(run.data, lines=True)
        rules = [r for r in cfg.get("rules", []) if _rule_applies(r, run)]
        c = curate(df, rules, first_n=cfg.get("first_n", run.settings["tables"]["per_group"]),
                   beyond_reason=cfg.get("beyond_reason", "beyond first_n"), time_col=f.get("time") or "created_on",
                   model_col=f["group"], id_col=f["id"])
        for w in c.warnings:
            out.warn(f"{run.name}: {w}")
        res = {"run": run.name, "status": "dry_run" if args.dry_run else "curated", "kept": len(c.data),
               "groups": int(c.data[f["group"]].nunique()) if len(c.data) else 0, "warnings": c.warnings}
        if not args.dry_run:
            lines = "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in c.data.to_dict("records"))
            atomic_write(run.out / "dataset.jsonl", lines)
            c.manifest.to_csv(run.out / "dataset_manifest.csv")
            project.mark_done(run, "curate")
        results.append(res)
    out.result({"runs": results}, lambda d: "\n".join(
        f"{r['run']}: {r['status']}" + (f", {r['kept']} answers from {r['groups']} groups" if "kept" in r else "")
        + (f" ({r['reason']})" if r.get("reason") else "") for r in d["runs"]))
    return OK


def _sweep_estimate(run, sample, prompt) -> tuple[int, float | None]:
    from flashtopic.vocab.sweep import load_cache

    model = run.settings["sweep"]["model"]
    cache = run.out / "entities_raw.jsonl"
    done = load_cache(cache, extractor=model, prompt=_sweep_hash(run, prompt)) if cache.exists() else {}
    todo = [t for d, t in sample.items() if d not in done]
    est = _price(model, sum(len(t) for t in todo) // 4 + 1500 * len(todo), 800 * len(todo)) if todo else 0.0
    if todo or not (run.out / "ngram_tags.jsonl").exists():  # new answers mean new n-grams to tag
        batches = math.ceil(run.settings["sweep"]["tag_top"] / 100)
        est = _add(est, _price(model, batches * 6000, batches * 3000))
    return len(todo), est


def cmd_sweep(args, out: Out) -> int:
    from flashtopic.vocab.pipeline import sweep_and_tag

    project = _project(args)
    results = []
    for run in _runs(project, args.runs):
        if project.up_to_date(run, "sweep") and not args.force:
            results.append({"run": run.name, "status": "up_to_date", "cost_usd": 0.0})
            continue
        _require(project, run, "sweep", out=out, dry_run=args.dry_run)
        rows, texts, groups, sample, prompt = _inputs(run)
        n_new, est = _sweep_estimate(run, sample, prompt)
        res = {"run": run.name, "sample": len(sample), "uncached": n_new, "estimate_usd": est}
        if args.dry_run:
            results.append({**res, "status": "dry_run"})
            continue
        _spend(out, args, project, run, est, f"sweeping {n_new} answers and tagging n-grams",
               f"flashtopic vocab sweep {run.name}")
        _llm(run)
        model = run.settings["sweep"]["model"]

        def spent(part, usd, run=run, model=model):  # each part goes to the ledger as it finishes
            if usd:
                project.record_cost(run, "sweep", usd, model=model, part=part)

        try:
            entities, tags, cost = sweep_and_tag(sample, groups, corpus_topic=_topic(run, prompt),
                                                 model=model, cache_dir=run.out,
                                                 roles=run.settings["sweep"]["roles"] or (),
                                                 tag_top=run.settings["sweep"]["tag_top"], log=_log_writer(out),
                                                 on_cost=spent)
        except RuntimeError as e:
            raise _llm_failure(run, "sweep", str(e)) from e
        missing = len(sample) - len(entities)
        if missing:
            raise CliError("PARTIAL", f"{run.name}: {missing} of {len(sample)} answers failed to sweep "
                           f"(${cost:.3f} spent); run it again to retry only those", exit=RETRY, retryable=True,
                           hint=f"flashtopic vocab sweep {run.name} --yes")
        project.mark_done(run, "sweep", cost=cost)
        results.append({**res, "status": "swept", "cost_usd": round(cost, 4), "tags": len(tags)})
    out.result({"runs": results}, lambda d: "\n".join(
        f"{r['run']}: {r['status']}" + (f", {r['uncached']} of {r['sample']} answers to sweep, about "
                                        f"{_fmt_usd(r['estimate_usd'])}" if r["status"] == "dry_run" else "")
        + (f", ${r['cost_usd']:.3f}" if r.get("cost_usd") else "") for r in d["runs"]))
    return OK


def _plan_estimate(run, replan: bool, resame: bool) -> float | None:
    from flashtopic.vocab.plan import load_plan

    model, path = run.settings["plan"]["model"], run.out / "plan.yaml"
    plan = load_plan(path) if path.exists() and not replan else None
    est = 0.0 if plan is not None else _price(model, 30000, 8000)
    if plan is None or plan.same is None or resame:
        est = _add(est, _price(model, 8000, 2000))
    return est


def _prompt_data(run, texts, groups, entities, tags, prompt):
    from flashtopic.vocab.pipeline import PromptData

    return [PromptData(run.name, prompt, texts, groups, entities, tags)]


def cmd_plan(args, out: Out) -> int:
    from flashtopic.vocab.pipeline import run_plan

    project = _project(args)
    results = []
    for run in _runs(project, args.runs):
        if project.up_to_date(run, "plan") and not (args.force or args.replan or args.resame):
            results.append({"run": run.name, "status": "up_to_date", "gate": project.status(run)["gates"]["plan"]})
            continue
        _need_done(project, run, "sweep", "plan")
        _require(project, run, "plan", out=out, dry_run=args.dry_run)
        rows, texts, groups, sample, prompt = _inputs(run)
        entities, tags = _swept(run, sample, prompt)
        est = _plan_estimate(run, args.replan, args.resame)
        if args.dry_run:
            results.append({"run": run.name, "status": "dry_run", "estimate_usd": est})
            continue
        _spend(out, args, project, run, est, "proposing the plan", f"flashtopic vocab plan {run.name}")
        _llm(run)
        r = run_plan(_prompt_data(run, texts, groups, entities, tags, prompt), run.out,
                     question=run.settings["plan"]["question"] or "", families=run.settings["families"],
                     plan_model=run.settings["plan"]["model"], extra_body=_extra_body(run),
                     min_docs=run.settings["tables"]["min_docs"], replan=args.replan, resame=args.resame,
                     stop_after="plan", log=_log_writer(out))
        project.record_cost(run, "plan", r.cost, model=run.settings["plan"]["model"])
        if r.plan is None:
            raise _llm_failure(run, "plan", f"no plan (${r.cost:.3f} spent): {r.error or 'see the log above'}")
        if r.plan.same is None:  # the plan is saved; the stage stays pending so a rerun proposes only these
            raise _llm_failure(run, "plan", f"plan.yaml is saved, but proposing its 'same' groups failed "
                                            f"(${r.cost:.3f} spent): {r.error or 'see the log above'}")
        project.mark_done(run, "plan", cost=r.cost)
        st = project.status(run)
        results.append({"run": run.name, "status": "proposed", "cost_usd": round(r.cost, 4),
                        "axes": [a.name for a in r.plan.axes], "gate": st["gates"]["plan"], "next": st["next"]})
    out.result({"runs": results}, lambda d: "\n".join(
        f"{r['run']}: {r['status']}" + (f", about {_fmt_usd(r['estimate_usd'])}" if r["status"] == "dry_run" else "")
        + (f", ${r['cost_usd']:.3f}, {len(r['axes'])} axes" if r["status"] == "proposed" else "")
        + (f"; plan gate {r['gate']['status']} ({r['gate']['hash8']})" if r.get("gate") else "") for r in d["runs"]))
    return OK


def cmd_approve(args, out: Out) -> int:
    from flashtopic.vocab.project import GateError

    project = _project(args)
    run = _runs(project, [args.run])[0]
    status, h8 = project.gate_status(run, args.gate)
    if args.gate == "tables" and run.vocab_file:
        raise CliError("USE_RELEASE", f"{run.name}: releasing the vocabulary is the approval of its tables", exit=USAGE,
                       hint=f"flashtopic vocab release {run.name} --confirm <hash from status>")
    if args.dry_run:
        ok = h8 is not None and args.confirm.strip().lower() == h8
        out.result({"run": run.name, "gate": args.gate, "status": status, "hash8": h8, "would_approve": ok},
                   lambda d: f"{d['run']}: {d['gate']} {d['status']} ({d['hash8']}); --confirm "
                             f"{'matches' if ok else 'does not match'}")
        return OK
    try:
        h8 = project.approve(run, args.gate, args.confirm)
    except GateError as e:
        raise CliError("CONFIRM_MISMATCH", str(e), exit=USAGE, hint=f"flashtopic vocab status {run.name}") from e
    out.result({"run": run.name, "gate": args.gate, "hash8": h8, "approved": True},
               lambda d: f"{d['run']}: {d['gate']} approved ({d['hash8']})")
    return OK


def _build_one(args, out: Out, project, run) -> dict:
    from flashtopic.vocab.pipeline import OfflineError, run_plan

    if run.vocab_file:
        raise CliError("USE_COUNT", f"{run.name}: its regexes live in {run.vocab_file}, which build would not read; "
                       "use count", exit=USAGE, hint=f"flashtopic vocab {'count' if run.drafted else 'draft'} {run.name}")
    if project.up_to_date(run, "build") and not args.force:
        return {"run": run.name, "status": "up_to_date"}
    _need_done(project, run, "sweep", "build")
    _gate(project, run, "plan")
    _require(project, run, "build")
    rows, texts, groups, sample, prompt = _inputs(run)
    entities, tags = _swept(run, sample, prompt)
    if args.dry_run:
        return {"run": run.name, "status": "dry_run", "answers": len(texts)}
    snap = project.snapshot(run)
    try:
        r = run_plan(_prompt_data(run, texts, groups, entities, tags, prompt), run.out,
                     question=run.settings["plan"]["question"] or "", families=run.settings["families"],
                     plan_model=run.settings["plan"]["model"] or "unused", min_docs=run.settings["tables"]["min_docs"],
                     concepts=run.settings.get("concepts"), precision_per_label=run.settings["judge"]["per_label"],
                     offline=True, log=_log_writer(out))
    except BaseException as e:
        if snap is not None:  # nothing was rebuilt: a snapshot of the unchanged outputs would only confuse `diff`
            shutil.rmtree(snap, ignore_errors=True)
        if isinstance(e, OfflineError):
            raise CliError("NOT_READY", f"{run.name}: {e}", hint=f"flashtopic vocab plan {run.name}") from e
        raise
    project.mark_done(run, "build")
    kinds = r.audit["kind"].value_counts().to_dict() if r.audit is not None else {}
    return {"run": run.name, "status": "built", "labels": len(r.vocab.labels()), "tables": len(r.vocab.tables),
            "answers": len(texts), "audit": kinds, "history": str(snap) if snap else None}


def _build_text(d: dict) -> str:
    return "\n".join(f"{r['run']}: {r['status']}" + (f", {r['labels']} labels in {r['tables']} tables over "
                                                      f"{r['answers']} answers; audit: "
                                                      + (", ".join(f"{k} {v}" for k, v in r["audit"].items()) or "clean")
                                                      if r["status"] == "built" else "") for r in d["runs"])


def cmd_build(args, out: Out) -> int:
    project = _project(args)
    out.result({"runs": [_build_one(args, out, project, run) for run in _runs(project, args.runs)]}, _build_text)
    return OK


DRAFT_HEADER = """The regexes behind the tables of {run}: edit this file, then `flashtopic vocab count {run}`.
Drafted once by flashtopic; nothing overwrites it. Keep it in git. `flashtopic vocab release {run}`
freezes it as a numbered version.
  a label is a regex, or a mapping with regex and any of:
    must_match / must_not_match: short texts the regex must / must not find
    cue, within: a second regex that must match in the same sentence (or clause)
    concept: <name>    instead of regex: the pattern shared in the concepts file
    was: [<old name>]  after a rename, so comparisons pair the rows up
  `flashtopic vocab merge {run} 'Table: A' B` merges two labels."""


def _need_vocab_setting(run) -> None:
    if not run.vocab_file:
        raise CliError("NO_VOCAB_FILE", f"{run.name}: flashtopic.yaml sets no vocab file; add "
                       "`vocab: vocab/{run}.yaml` to defaults", exit=CONFIG, hint=f"flashtopic vocab config {run.name}")


def _need_intact(run, rel: dict) -> None:
    """Stop when the last release file was edited or damaged: restore it before anything builds on it."""
    if rel["status"] == "broken":
        raise CliError("BAD_RELEASE", rel["problem"], exit=CHECK, hint=f"flashtopic vocab releases {run.name}",
                       details={"run": run.name, **rel})


def _need_vocab(run) -> None:
    _need_vocab_setting(run)
    if not run.drafted:
        raise CliError("NOT_READY", f"{run.name}: {run.vocab_file} does not exist yet",
                       hint=f"flashtopic vocab draft {run.name}")


def _link_concepts(d: dict, concepts) -> dict:
    """A drafted vocabulary dict whose concept labels say ``concept: <name>`` rather than repeat
    the pattern, so editing the concept changes every table that uses it."""
    from flashtopic.vocab.plan import load_concepts

    cs = load_concepts(concepts)
    for spec in d["tables"].values():
        for name, lab in spec["labels"].items():
            note = lab.get("note", "") if isinstance(lab, dict) else ""
            c = next((c for c in cs if note.startswith(f"hand-written pattern (concept {c})")), None)
            if c is None or lab["regex"] != cs[c]["regex"]:
                continue
            own = {k: [x for x in lab.get(k) or [] if x not in cs[c][k]] for k in ("must_match", "must_not_match")}
            rest = {k: v for k, v in lab.items() if k not in ("regex", "note", *own)}
            spec["labels"][name] = {"concept": c, **rest, **{k: v for k, v in own.items() if v}}
    return d


def _draft(args, out: Out, project, run) -> Path:
    """A fresh draft from the plan, in <out>/draft/. Never calls an LLM."""
    from flashtopic.vocab.pipeline import OfflineError, run_plan

    _need_done(project, run, "sweep", "draft")
    _gate(project, run, "plan")
    _require(project, run, "build")
    _, texts, groups, sample, prompt = _inputs(run)
    entities, tags = _swept(run, sample, prompt)
    work = run.out / "draft"
    work.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(run.out / "plan.yaml", work / "plan.yaml")
    try:
        run_plan(_prompt_data(run, texts, groups, entities, tags, prompt), work,
                 question=run.settings["plan"]["question"] or "", families=run.settings["families"],
                 plan_model=run.settings["plan"]["model"] or "unused", min_docs=run.settings["tables"]["min_docs"],
                 concepts=run.settings.get("concepts"), precision_per_label=run.settings["judge"]["per_label"],
                 offline=True, log=_log_writer(out))
    except OfflineError as e:
        raise CliError("NOT_READY", f"{run.name}: {e}", hint=f"flashtopic vocab plan {run.name}") from e
    return work / "vocab.yaml"


def cmd_draft(args, out: Out) -> int:
    import yaml

    from flashtopic.vocab.project import atomic_write
    from flashtopic.vocab.vocabulary import load_vocabulary

    project = _project(args)
    results = []
    for run in _runs(project, args.runs):
        _need_vocab_setting(run)
        built = run.out / "vocab.yaml"
        if args.from_build and run.drafted:
            raise CliError("EXISTS", f"{run.name}: {run.vocab_file} already exists, and draft never overwrites it",
                           exit=USAGE, hint=f"flashtopic vocab count {run.name}")
        if args.from_build and not built.exists():
            raise CliError("NOT_READY", f"{run.name}: there is no earlier build in {run.out}",
                           hint=f"flashtopic vocab draft {run.name}")
        if args.dry_run:
            if not args.from_build:
                _need_done(project, run, "sweep", "draft")
                _gate(project, run, "plan")
            results.append({"run": run.name, "status": "dry_run", "vocab": str(run.vocab_file), "exists": run.drafted})
            continue
        src = built if args.from_build else _draft(args, out, project, run)
        new = load_vocabulary(src)
        if run.drafted:  # yours stays as it is; say what a fresh draft has that it doesn't
            mine = project.vocabulary(run)
            have = set(mine.keys()) | {f"{lab.table}: {w}" for lab in mine.labels() for w in lab.was}
            extra = [{"label": k, "regex": new[k].regex} for k in new.keys() if k not in have]
            _truncated(out, min(len(extra), args.limit), len(extra), "labels", f"raise --limit or read {src}")
            results.append({"run": run.name, "status": "kept", "vocab": str(run.vocab_file), "draft": str(src),
                            "n_not_in_yours": len(extra), "not_in_yours": extra[:args.limit]})
            continue
        d = new.to_dict()
        if run.settings.get("concepts"):
            d = _link_concepts(d, run.settings["concepts"])
        head = "".join(f"# {x}\n" for x in DRAFT_HEADER.format(run=run.name).splitlines())
        atomic_write(run.vocab_file, head + yaml.safe_dump(d, allow_unicode=True, sort_keys=False, width=1000))
        results.append({"run": run.name, "status": "drafted", "vocab": str(run.vocab_file),
                        "labels": len(new.labels()), "tables": len(new.tables), "next": project.status(run)["next"]})

    def human(d):
        lines = []
        for r in d["runs"]:
            if r["status"] == "drafted":
                lines.append(f"{r['run']}: wrote {r['vocab']} ({r['labels']} labels in {r['tables']} tables); commit it, then edit it")
            elif r["status"] == "kept":
                lines.append(f"{r['run']}: {r['vocab']} left as it is; a fresh draft has {r['n_not_in_yours']} labels it doesn't"
                             + (f" ({r['draft']})" if r["n_not_in_yours"] else ""))
                lines += [f"  + {x['label']}: {x['regex']}" for x in r["not_in_yours"]]
            else:
                lines.append(f"{r['run']}: would " + ("compare a fresh draft with " if r["exists"] else "write ") + r["vocab"])
        return "\n".join(lines)

    out.result({"runs": results}, human)
    return OK


def _write_tables(run, vocab, dest: Path, texts, groups, *, release: int | None, out: Out):
    """Count ``vocab`` into ``dest``, with the vocabulary used and ``tables.json``, which says
    exactly which regexes and answers the tables come from."""
    from flashtopic import __version__
    from flashtopic.vocab.pipeline import count_vocabulary
    from flashtopic.vocab.project import atomic_write, stance_tables
    from flashtopic.vocab.release import answers_hash, content_hash
    from flashtopic.vocab.vocabulary import save_vocabulary

    _, audit = count_vocabulary({run.name: texts}, {run.name: groups}, vocab, dest, families=run.settings["families"],
                                stance_tables=stance_tables(run), precision_per_label=run.settings["judge"]["per_label"],
                                log=_log_writer(out))
    save_vocabulary(vocab, dest / "vocab.yaml", header="A copy of the vocabulary these tables were counted with. Edits here do nothing.")
    info = {"id": run.name, "release": release, "content_hash": content_hash(vocab),
            "answers": {"n_docs": len(texts), "hash": answers_hash(texts, groups)}, "flashtopic": __version__}
    atomic_write(dest / "tables.json", json.dumps(info, indent=2) + "\n")
    return audit, info


def _load_release(run, version: int):
    from flashtopic.vocab.release import ReleaseError, list_releases, load_release, release_path

    p = release_path(run.release_dir, version)
    if not p.exists():
        have = ", ".join(x.stem for x in list_releases(run.release_dir)) or "none"
        raise CliError("UNKNOWN_RELEASE", f"{run.name}: no release v{version} in {run.release_dir}; releases: {have}", exit=USAGE)
    try:
        return load_release(p)
    except ReleaseError as e:
        raise CliError("BAD_RELEASE", str(e), exit=CHECK) from e


def _same_answers(run, release, texts, groups, *, force: bool, dry_run: bool, out: Out) -> bool | None:
    """Whether the answers about to be counted are the ones ``release`` was made from (None: the
    release doesn't say). Different answers give different tables, so they need --force."""
    from flashtopic.vocab.release import answers_hash

    want = (release.header.get("answers") or {}).get("hash")
    if not want:
        out.warn(f"{run.name}: v{release.version} doesn't record its answers; the tables may not be the ones released")
        return None
    if answers_hash(texts, groups) == want:
        return True
    n = (release.header.get("answers") or {}).get("n_docs")
    why = (f"{run.name}: the answers differ from those v{release.version} was released with "
           f"({len(texts)} answers now, {n} then, or the same number with other texts or groups), so its tables "
           "would not be rebuilt; the data, curation or the tables settings changed")
    if not (force or dry_run):
        raise CliError("ANSWERS_CHANGED", why, hint=f"flashtopic vocab count {run.name} --release {release.version} --force")
    out.warn(why + ("" if dry_run else "; counting them anyway (--force)"))
    return False


def _count_one(args, out: Out, project, run) -> dict:
    if args.release is None:
        _need_vocab(run)
        if project.up_to_date(run, "build") and not args.force:
            return {"run": run.name, "status": "up_to_date"}
        vocab, rel = project.vocabulary(run), project.release_status(run)
        dest, version = run.out, rel["version"] if rel["status"] == "released" else None
    else:
        release = _load_release(run, args.release)
        vocab, version = release.vocab, args.release
        dest = run.out / "releases" / f"v{version}"
    if run.settings.get("curation"):
        _need_done(project, run, "curate", "count")
    _require(project, run, "build")
    _, texts, groups, _, _ = _inputs(run)
    same = None
    if args.release is not None:
        same = _same_answers(run, release, texts, groups, force=args.force, dry_run=args.dry_run, out=out)
    if args.dry_run:
        return {"run": run.name, "status": "dry_run", "answers": len(texts), "path": str(dest), "same_answers": same}
    snap = project.snapshot(run) if args.release is None else None
    try:
        audit, info = _write_tables(run, vocab, dest, texts, groups, release=version, out=out)
    except BaseException:
        if snap is not None:
            for f in snap.iterdir():  # put the last complete count back
                shutil.copy2(f, run.out / f.name)
            shutil.rmtree(snap, ignore_errors=True)
        raise
    if args.release is None:
        project.mark_done(run, "build")
    return {"run": run.name, "status": "counted", "release": version, "same_answers": same,
            "content_hash": info["content_hash"],
            "labels": len(vocab.labels()), "tables": len(vocab.tables), "answers": len(texts),
            "audit": audit["kind"].value_counts().to_dict(), "path": str(dest / "kw_tables.csv"),
            "history": str(snap) if snap else None}


def cmd_count(args, out: Out) -> int:
    project = _project(args)
    out.result({"runs": [_count_one(args, out, project, run) for run in _runs(project, args.runs)]}, lambda d: "\n".join(
        f"{r['run']}: {r['status']}" + (
            f", {r['labels']} labels in {r['tables']} tables over {r['answers']} answers"
            + (f" (release v{r['release']})" if r["release"] else "") + "; audit: "
            + (", ".join(f"{k} {v}" for k, v in r["audit"].items()) or "clean") + f"\n  {r['path']}"
            if r["status"] == "counted" else "") for r in d["runs"]))
    return OK


def cmd_merge(args, out: Out) -> int:
    import tempfile

    from flashtopic.vocab.edit import merge_in_file

    project = _project(args)
    run = _runs(project, [args.run])[0]
    _need_vocab(run)
    vocab = project.vocabulary(run)
    first = _find_label(vocab, args.label)
    table, name = first.split(": ", 1)
    names = [name]
    for x in args.labels:
        key = _find_label(vocab, x if x.startswith(f"{table}: ") else f"{table}: {x}")
        names.append(key.split(": ", 1)[1])
    path = run.vocab_file
    try:
        with tempfile.TemporaryDirectory() as tmp:
            if args.dry_run:
                path = Path(shutil.copy(run.vocab_file, tmp))
            lab = merge_in_file(path, table, names, args.name)
    except ValueError as e:
        raise CliError("CANNOT_MERGE", str(e), exit=USAGE) from e
    new = project.vocabulary(run)[lab.key].regex if not args.dry_run else vocab[first].regex if len(names) == 1 else lab.regex
    out.result({"run": run.name, "label": lab.key, "was": lab.was, "regex": new, "written": not args.dry_run},
               lambda d: f"{d['label']} (was: {', '.join(d['was'])})\n  regex: {d['regex']}"
                         + ("" if d["written"] else "\n  dry run: nothing written"))
    return OK


def cmd_release(args, out: Out) -> int:
    """Freeze the reviewed vocabulary. A person's decision: it is the approval of the tables."""
    from flashtopic.vocab.project import atomic_write
    from flashtopic.vocab.release import ReleaseError, answers_hash, git_source, list_releases, write_release

    project = _project(args)
    run = _runs(project, [args.run])[0]
    _need_vocab(run)
    rel = project.release_status(run)
    _need_intact(run, rel)
    if rel["status"] == "released":
        out.result({"run": run.name, "status": "up_to_date", "version": rel["version"]},
                   lambda d: f"{d['run']}: nothing changed since v{d['version']}")
        return OK
    _need_done(project, run, "build", "release")
    if args.confirm.strip().lower() != rel["hash8"]:
        raise CliError("CONFIRM_MISMATCH", f"{run.name}: --confirm {args.confirm!r} does not match the vocabulary as it is "
                       f"now ({rel['hash8']}); look again before releasing", exit=USAGE, hint=f"flashtopic vocab status {run.name}")
    failures = _check_one(project, run, 0)["failures"]
    if failures:
        raise CliError("CHECK_FAILED", f"{run.name}: check fails ({', '.join(f'{k} {v}' for k, v in failures.items())})",
                       exit=CHECK, hint=f"flashtopic vocab check {run.name}")
    if not project.up_to_date(run, "judge"):
        out.warn(f"{run.name}: no judge verdicts for this vocabulary")
    rows, texts, groups, _, prompt = _inputs(run)
    prompts = list(dict.fromkeys(r["prompt"] for r in rows if r["prompt"])) or [run.name]
    concepts = run.settings.get("concepts")
    try:
        source = git_source(run.vocab_file, *([concepts] if concepts else []))
        if args.dry_run:
            n = len(list_releases(run.release_dir)) + 1
            out.result({"run": run.name, "status": "dry_run", "version": n, "source": source},
                       lambda d: f"{d['run']}: would release v{d['version']} from commit {d['source']['commit'][:8]}")
            return OK
        r = write_release(project.vocabulary(run), run.release_dir, id=run.name, title=run.settings["title"] or prompt or run.name,
                          prompts=prompts, source=source, changes=args.changes or "",
                          answers={"n_docs": len(texts), "hash": answers_hash(texts, groups)})
    except ReleaseError as e:
        raise CliError("NOT_RELEASED", f"{run.name}: {e}", hint=f"flashtopic vocab status {run.name}") from e
    info = run.out / "tables.json"  # the tables just reviewed are this release's tables
    atomic_write(info, json.dumps({**json.loads(info.read_text(encoding="utf-8")), "release": r.version}, indent=2) + "\n")
    out.result({"run": run.name, "status": "released", "version": r.version, "content_hash": r.content_hash, "path": str(r.path)},
               lambda d: f"{d['run']}: released v{d['version']} → {d['path']}; commit it")
    return OK


def cmd_releases(args, out: Out) -> int:
    from flashtopic.vocab.release import ReleaseError, list_releases, load_release

    project = _project(args)
    results = []
    for run in _runs(project, args.runs):
        rows = []
        for p in list_releases(run.release_dir):
            try:
                r = load_release(p)
                rows.append({"version": r.version, "ok": True, "created_at": str(r.header["created_at"]),
                             "labels": len(r.vocab.labels()), "content_hash": r.content_hash,
                             "commit": r.header["source"].get("commit"), "changes": r.header.get("changes", ""), "path": str(p)})
            except ReleaseError as e:
                rows.append({"version": int(p.stem[1:]), "ok": False, "problem": str(e), "path": str(p)})
        results.append({"run": run.name, "releases": rows})

    def human(d):
        lines = []
        for r in d["runs"]:
            lines.append(f"{r['run']}:" + ("" if r["releases"] else " no releases"))
            lines += [f"  v{x['version']}  {x['created_at'][:10]}  {x['labels']} labels  {x['content_hash'][7:15]}  {x['changes']}".rstrip()
                      if x["ok"] else f"  v{x['version']}  BROKEN: {x['problem']}" for x in r["releases"]]
        return "\n".join(lines)

    out.result({"runs": results}, human)
    bad = [x["path"] for r in results for x in r["releases"] if not x["ok"]]
    if bad:
        raise CliError("BAD_RELEASE", f"not as released: {', '.join(bad)}", exit=CHECK)
    return OK


def _check_one(project, run, limit: int) -> dict:
    import pandas as pd

    _need_done(project, run, "build", "check")
    fail_on = set(run.settings["check"]["fail_on"])
    audit = pd.read_csv(run.out / "audit.csv").fillna("")
    items = [{"label": a.label, "kind": a.kind, "detail": a.detail, "fails": a.kind in fail_on}
             for a in audit.itertuples()]
    files = [str(run.out / "audit.csv")]
    prec = run.out / "precision.csv"
    if prec.exists() and project.up_to_date(run, "judge"):
        files.append(str(prec))
        floor = run.settings["check"]["min_precision"]
        for p in pd.read_csv(prec).itertuples():
            if not pd.isna(p.precision) and p.precision < floor:
                items.append({"label": p.label, "kind": "low_precision", "fails": "low_precision" in fail_on,
                              "detail": f"precision {p.precision:.2f} < {floor} ({p.no} no of {p.judged} judged)"})
    items.sort(key=lambda x: (not x["fails"], x["kind"], x["label"]))
    count = lambda fails: {k: sum(1 for i in items if i["kind"] == k and i["fails"] == fails)  # noqa: E731
                           for k in sorted({i["kind"] for i in items if i["fails"] == fails})}
    return {"run": run.name, "failures": count(True), "warnings": count(False), "total": len(items),
            "items": items[:limit], "files": files}


def cmd_check(args, out: Out) -> int:
    project = _project(args)
    runs = _runs(project, args.runs)
    results = [_check_one(project, run, args.limit) for run in runs]
    data: dict = {"runs": results}
    if len(runs) > 1:
        from flashtopic.vocab.plan import consistency_report
        from flashtopic.vocab.vocabulary import load_vocabulary

        rep = consistency_report({r.name: load_vocabulary(r.out / "vocab.yaml") for r in runs},
                                 runs[0].settings.get("concepts"))
        data["consistency"] = rep.head(args.limit).to_dict("records")
        _truncated(out, min(len(rep), args.limit), len(rep), "consistency rows", "raise --limit")
    for r in results:
        _truncated(out, len(r["items"]), r["total"], f"findings for {r['run']}", f"raise --limit or read {r['files'][0]}")

    def human(d):
        lines = []
        for r in d["runs"]:
            fails = ", ".join(f"{k} {v}" for k, v in r["failures"].items()) or "none"
            warns = ", ".join(f"{k} {v}" for k, v in r["warnings"].items()) or "none"
            lines.append(f"{r['run']}: failures: {fails}; warnings: {warns}")
            lines += [f"  {'FAIL' if i['fails'] else 'warn'} {i['kind']:<15} {i['label']}: {i['detail']}" for i in r["items"]]
        for c in d.get("consistency", []):
            lines.append(f"  consistency: {c}")
        return "\n".join(lines)

    out.result(data, human)
    failed = [r["run"] for r in results if r["failures"]]
    if failed:
        raise CliError("CHECK_FAILED", f"check found failures in {', '.join(failed)}", exit=CHECK,
                       hint=f"flashtopic vocab show {failed[0]} --label <label>", details=None)
    return OK


def _find_label(vocab, name: str) -> str:
    keys = vocab.keys()
    if name in keys:
        return name
    low = {k.lower(): k for k in keys}
    if name.lower() in low:
        return low[name.lower()]
    bare = [k for k in keys if k.split(": ", 1)[-1].lower() == name.lower()]
    if len(bare) == 1:
        return bare[0]
    close = difflib.get_close_matches(name, keys, n=3, cutoff=0.5) or bare
    raise CliError("UNKNOWN_LABEL", f"no label {name!r}" + (f" (did you mean {', '.join(map(repr, close))}?)" if close else ""),
                   exit=USAGE, details=keys[:50], hint="flashtopic vocab show RUN --label '<Table>: <Label>'")


def cmd_show(args, out: Out) -> int:
    import pandas as pd

    from flashtopic.vocab.checks import context_words, label_examples, misses
    from flashtopic.vocab.vocabulary import load_vocabulary

    project = _project(args)
    run = _runs(project, [args.run])[0]
    _need_done(project, run, "build", "show")
    vocab = load_vocabulary(run.out / "vocab.yaml")
    key = _find_label(vocab, args.label)
    lab = vocab[key]
    _, texts, _, _, _ = _inputs(run)
    audit = pd.read_csv(run.out / "audit.csv").fillna("")
    d: dict = {"run": run.name, "label": key, "table": lab.table, "regex": lab.regex, "note": lab.note,
               "cue": lab.cue, "must_match": lab.must_match, "must_not_match": lab.must_not_match,
               "audit": audit[audit.label == key][["kind", "detail"]].to_dict("records"),
               "matches": label_examples(texts, vocab, k=args.limit, labels=[key])[["doc_id", "snippet"]].to_dict("records"),
               "context": context_words(texts, lab.regex, top=args.limit).to_dict("records")}
    if args.cue:
        d["misses"] = misses(texts, vocab, key, args.cue, k=args.limit).to_dict("records")
    judged = run.out / "precision_judged.csv"
    if judged.exists():
        j = pd.read_csv(judged).fillna("")
        j = j[j.label == key]
        cols = [c for c in ("verdict", "reason", "sentence", "match") if c in j.columns]
        d["verdicts"] = j[cols].head(args.limit).to_dict("records")

    def human(d):
        lines = [f"{d['label']}", f"  regex: {d['regex']}"]
        lines += [f"  note: {d['note']}"] if d["note"] else []
        lines += [f"  audit: {a['kind']}: {a['detail']}" for a in d["audit"]]
        lines += ["  matches (answer text, shown as data):"] + [f"    [{m['doc_id']}] {m['snippet']}" for m in d["matches"]]
        if "misses" in d:
            lines += [f"  cue {args.cue!r} without the label:"] + [f"    [{m['doc_id']}] {m['snippet']}" for m in d["misses"]]
        lines += ["  words near a match: " + ", ".join(f"{c['word']} ({c['n_docs']})" for c in d["context"])]
        lines += [f"  verdict {v.get('verdict')}: {v.get('reason', '')}" for v in d.get("verdicts", [])]
        return "\n".join(lines)

    out.result(d, human)
    return OK


def _judge_estimate(run, n_rows: int) -> float | None:
    j = run.settings["judge"]
    if j["backend"] != "api":
        return 0.0
    batches = math.ceil(n_rows / 20)
    return _price(j["model"], batches * 3000, batches * 1200)


def cmd_judge(args, out: Out) -> int:
    import pandas as pd

    from flashtopic.llm import is_transient
    from flashtopic.vocab.precision import precision_summary, run_judge_precision
    from flashtopic.vocab.vocabulary import load_vocabulary

    project = _project(args)
    results, partial = [], []
    for run in _runs(project, args.runs):
        if project.up_to_date(run, "judge") and not args.force:
            results.append({"run": run.name, "status": "up_to_date"})
            continue
        _need_done(project, run, "build", "judge")
        _require(project, run, "judge", out=out, dry_run=args.dry_run)
        sample = pd.read_csv(run.out / "precision_sample.csv")
        est = _judge_estimate(run, len(sample))
        j = run.settings["judge"]
        if args.dry_run:
            results.append({"run": run.name, "status": "dry_run", "sentences": len(sample), "estimate_usd": est,
                            "note": "upper bound: cached verdicts cost nothing"})
            continue
        _spend(out, args, project, run, est, f"judging {len(sample)} matches", f"flashtopic vocab judge {run.name}")
        if j["backend"] == "api":
            _llm(run)
        rows, _, _, _, prompt = _inputs(run)
        judged, cost = run_judge_precision(sample, load_vocabulary(run.out / "vocab.yaml"),
                                           model=j["model"] or "haiku", backend=j["backend"],
                                           corpus=_topic(run, prompt) or "texts",
                                           cache_path=run.out / "precision_calls.jsonl")
        project.record_cost(run, "judge", cost, model=j["model"])
        judged.to_csv(run.out / "precision_judged.csv", index=False)
        summ = precision_summary(judged)
        summ.to_csv(run.out / "precision.csv", index=False)
        errors = int((judged["verdict"] == "error").sum())
        if errors == len(judged) and len(judged):
            reasons = [str(x) for x in judged.get("reason", pd.Series(dtype=str)).fillna("")]
            why = next((x for x in reasons if is_transient(x)), reasons[0] if reasons else "")
            raise _llm_failure(run, "judge", f"every verdict failed (${cost:.3f} spent): {why}")
        if not errors:  # with failed verdicts the stage stays pending: a rerun retries only those
            project.mark_done(run, "judge", cost=cost)
        else:
            reasons = [str(x) for x in judged.loc[judged["verdict"] == "error", "reason"].fillna("")]
            partial.append((run.name, any(is_transient(x) for x in reasons), errors, reasons[0] if reasons else ""))
        floor = run.settings["check"]["min_precision"]
        low = summ[summ.precision < floor]
        results.append({"run": run.name, "status": "judged", "cost_usd": round(cost, 4), "labels": len(summ),
                        "below_floor": low[["label", "precision"]].head(args.limit).to_dict("records"),
                        "errors": errors})
    out.result({"runs": results}, lambda d: "\n".join(
        f"{r['run']}: {r['status']}" + (f", about {_fmt_usd(r['estimate_usd'])} for {r['sentences']} matches"
                                        if r["status"] == "dry_run" else "")
        + (f", ${r['cost_usd']:.3f}, {len(r['below_floor'])} of {r['labels']} labels below the precision floor"
           if r["status"] == "judged" else "") for r in d["runs"]))
    if partial:
        name, transient, n, why = partial[0]
        raise CliError("PARTIAL", f"{', '.join(f'{p[0]}: {p[2]} verdicts failed' for p in partial)}; first: {why[:200]}"
                       "; the judge stage stays pending, and a rerun asks again only for those (the rest are cached)",
                       exit=RETRY if transient else FAILURE, retryable=transient,
                       hint=f"flashtopic vocab judge {name} --yes")
    return OK


def cmd_diff(args, out: Out) -> int:
    import pandas as pd

    from flashtopic.vocab.vocabulary import load_vocabulary

    project = _project(args)
    run = _runs(project, [args.run])[0]
    if args.release is not None:
        return _diff_release(args, out, project, run)
    hist = project.history(run)
    if not hist:
        out.result({"run": run.name, "since": None, "labels": {}, "shares": []},
                   lambda d: f"{run.name}: no earlier build to compare with")
        return OK
    names = [h.name for h in hist]
    since = str(args.since) if args.since is not None else names[-1]
    if since not in names:
        raise CliError("UNKNOWN_SNAPSHOT", f"no snapshot {since}; snapshots: {', '.join(names)}", exit=USAGE)
    old_dir = run.out / ".history" / since
    old = load_vocabulary(old_dir / "vocab.yaml") if (old_dir / "vocab.yaml").exists() else None
    new = load_vocabulary(run.out / "vocab.yaml")
    tables = None
    if (old_dir / "kw_tables.csv").exists():
        tables = pd.read_csv(old_dir / "kw_tables.csv"), pd.read_csv(run.out / "kw_tables.csv")
    extra: dict = {"since": since}
    infos = [json.loads(f.read_text(encoding="utf-8")) for f in (old_dir / "tables.json", run.out / "tables.json")
             if f.exists()]
    if len(infos) == 2:  # both say which answers they counted: share changes may come from the answers
        extra["answers_changed"] = infos[0]["answers"]["hash"] != infos[1]["answers"]["hash"]
    _diff(args, out, run, old, new, tables, f"snapshot {since}", extra)
    return OK


def _diff_release(args, out: Out, project, run) -> int:
    """The vocabulary as it is now against a release, both counted on the same answers: every
    share change comes from the regexes."""
    from flashtopic.vocab.match import match_matrix, shares

    _need_vocab(run)
    old, new = _load_release(run, args.release).vocab, project.vocabulary(run)
    _, texts, groups, _, _ = _inputs(run)
    tables = tuple(shares(match_matrix(texts, v), groups) for v in (old, new))
    _diff(args, out, run, old, new, tables, f"release v{args.release}", {"since": None, "release": args.release})
    return OK


def _renamed(old, new) -> dict[str, str]:
    """Old label key → the label it became, by the ``was`` lists."""
    gone = set(old.keys()) - set(new.keys()) if old else set()
    return {k: lab.key for lab in new.labels() for w in lab.was if (k := f"{lab.table}: {w}") in gone}


def _diff(args, out: Out, run, old, new, tables, what: str, extra: dict) -> None:
    import pandas as pd

    moved = _renamed(old, new)
    into: dict[str, list[str]] = {}
    for a, b in moved.items():
        into.setdefault(b, []).append(a)
    o = {k: old[k].regex for k in old.keys()} if old else {}
    n = {k: new[k].regex for k in new.keys()}
    labels = {"added": sorted(set(n) - set(o) - set(into)), "removed": sorted(set(o) - set(n) - set(moved)),
              "renamed": [{"label": b, "was": a} for b, a in sorted(into.items())],
              "changed": [{"label": k, "before": o[k], "after": n[k]} for k in sorted(set(o) & set(n)) if o[k] != n[k]]}
    shares: list[dict] = []
    if tables is not None:
        a, b = tables
        # a renamed label is compared with its old row, a merged one with the row it was merged into
        plain = {v[0]: k for k, v in into.items() if k not in o}
        key = a.table + ": " + a.label
        a = a[~key.isin(set(moved) - set(plain))].copy()
        a["label"] = [plain[k].split(": ", 1)[1] if k in plain else lab for k, lab in zip(a.table + ": " + a.label, a.label)]
        if "by" in a.columns and "by" in b.columns:
            a, b = a[a.by == "model"], b[b.by == "model"]
        keys = ["table", "label", "group"]
        m = a[keys + ["share"]].merge(b[keys + ["share"]], on=keys, how="outer", suffixes=("_before", "_after")).fillna(0)
        m["delta"] = (m.share_after - m.share_before).round(4)
        m = m[m.delta != 0]
        top = pd.concat([m[m.group == "All"], m[m.group != "All"].loc[lambda x: x.delta.abs().groupby(x.label).idxmax()]
                         if len(m[m.group != "All"]) else m.iloc[:0]])
        top = top.reindex(top.delta.abs().sort_values(ascending=False).index)
        _truncated(out, min(len(top), args.limit), len(top), "share changes", "raise --limit")
        shares = top.head(args.limit).rename(columns={"share_before": "before", "share_after": "after"}).to_dict("records")

    def human(d):
        lines = [f"{d['run']}: changes since {what}"]
        if d.get("answers_changed"):
            lines.append("  note: the answers changed too, so share changes are not only from the regexes")
        lines += [f"  + {k}" for k in d["labels"]["added"]] + [f"  - {k}" for k in d["labels"]["removed"]]
        lines += [f"  = {c['label']} (was: {', '.join(x.split(': ', 1)[1] for x in c['was'])})" for c in d["labels"]["renamed"]]
        lines += [f"  ~ {c['label']}: {c['before']}  →  {c['after']}" for c in d["labels"]["changed"]]
        lines += [f"  share {s['label']} [{s['group']}]: {s['before']:.3f} → {s['after']:.3f}" for s in d["shares"]]
        return "\n".join(lines)

    out.result({"run": run.name, **extra, "labels": labels, "shares": shares}, human)


def cmd_site(args, out: Out) -> int:
    import pandas as pd

    from flashtopic.vocab import site

    project = _project(args)
    cfg = project.raw.get("site") or {}
    if not cfg.get("runs"):
        raise CliError("BAD_CONFIG", "flashtopic.yaml has no site.runs", exit=CONFIG)
    runs = _runs(project, cfg["runs"])
    for r in runs:
        if r.vocab_file:  # the page shows a release's tables
            _need_vocab(r)
            rel = project.release_status(r)
            _need_intact(r, rel)
            if rel["status"] != "released":
                raise CliError("GATE_NOT_APPROVED", f"{r.name}: the vocabulary "
                               + ("has no release yet" if rel["version"] is None else f"changed since v{rel['version']}"),
                               exit=GATE, hint=f"flashtopic vocab status {r.name}", details={"run": r.name, **rel})
            _need_done(project, r, "build", "site")
    blocked = [r for r in runs if not r.vocab_file and project.gate_status(r, "tables")[0] != "approved"]
    if blocked:
        r = blocked[0]
        _gate(project, r, "tables")
    dest = project._abs(cfg.get("out") or "site")
    if args.dry_run:
        out.result({"path": str(dest / "index.html"), "runs": [r.name for r in runs], "written": False},
                   lambda d: f"would write {d['path']} from {', '.join(d['runs'])}")
        return OK
    questions = []
    for r in runs:
        rows = _rows(r)
        answers = pd.DataFrame([{"prompt": x["prompt"], "model": x["model"], "text": x["text"]} for x in rows])
        questions.append(site.question_data(r.out, r.name, answers, prompt=rows[0]["prompt"] or None))
    page = site.build(questions, dest, title=cfg.get("title") or "Answer tables", intro=cfg.get("intro") or "",
                      families=[tuple(f) for f in runs[0].settings["families"]])
    out.result({"path": str(page), "runs": [r.name for r in runs], "written": True}, lambda d: f"wrote {d['path']}")
    return OK


def cmd_run(args, out: Out) -> int:
    """Every stage up to the next gate, per run."""
    project = _project(args)
    if args.dry_run:
        plans = []
        for run in _runs(project, args.runs):
            st = project.status(run)
            todo = [k for k, v in st["stages"].items() if v["status"] != "done"]
            plans.append({"run": run.name, "pending": todo, "gates": st["gates"], "next": st["next"]})
        out.result({"runs": plans, "dry_run": True}, lambda d: "\n".join(
            f"{r['run']}: would run {', '.join(r['pending']) or 'nothing'}, stopping at any unapproved gate; "
            f"next: {r['next'] or 'nothing'}" for r in d["runs"]))
        return OK
    results, stopped = [], []
    for run in _runs(project, args.runs):
        steps = []
        one = argparse.Namespace(**{**vars(args), "runs": [run.name], "replan": False, "resame": False})
        quiet = Out(json=True, quiet=out.quiet, verbose=out.verbose, debug=out.debug, no_input=out.no_input)
        for stage, fn in (("curate", cmd_curate), ("sweep", cmd_sweep), ("plan", cmd_plan)):
            if stage == "curate" and not run.settings.get("curation") or stage != "curate" and run.drafted:
                continue
            if not project.up_to_date(run, stage):
                _silent(fn, one, quiet)
                steps.append(stage)
        if not run.drafted and project.gate_status(run, "plan")[0] != "approved":
            results.append({"run": run.name, "steps": steps, "stopped_at": "plan", "gate": project.status(run)["gates"]["plan"]})
            stopped.append(run.name)
            continue
        if run.vocab_file and not run.drafted:
            _silent(cmd_draft, argparse.Namespace(**{**vars(one), "from_build": False}), quiet)
            steps.append("draft")
        one.release = None
        for stage, fn in (("build", cmd_count if run.vocab_file else cmd_build), ("judge", cmd_judge)):
            if not project.up_to_date(run, stage):
                _silent(fn, one, quiet)
                steps.append(_verb(run, stage))
        if run.vocab_file:
            rel = project.release_status(run)
            _need_intact(run, rel)
            stop = None if rel["status"] == "released" else "release"
            if stop:
                stopped.append(run.name)
            results.append({"run": run.name, "steps": steps, "stopped_at": stop, "gate": rel if stop else None})
            continue
        stop = None if project.gate_status(run, "tables")[0] == "approved" else "tables"
        if stop:
            stopped.append(run.name)
        results.append({"run": run.name, "steps": steps, "stopped_at": stop,
                        "gate": project.status(run)["gates"][stop] if stop else None})
    out.result({"runs": results}, lambda d: "\n".join(
        f"{r['run']}: ran {', '.join(r['steps']) or 'nothing (up to date)'}"
        + (f"; stopped at the {r['stopped_at']} gate ({r['gate']['hash8']}): review, then {'release' if r['stopped_at'] == 'release' else 'approve'}" if r["stopped_at"] else "")
        for r in d["runs"]))
    if stopped:
        r = next(x for x in results if x["stopped_at"])
        raise CliError("GATE_NOT_APPROVED", f"stopped at a gate for {', '.join(stopped)}", exit=GATE,
                       hint=f"flashtopic vocab status {r['run']}", details=[x for x in results if x["stopped_at"]])
    return OK


def _silent(fn, args, out: Out) -> None:
    """Run a step inside `run`: its own result is not printed; its errors still stop `run`."""
    saved = sys.stdout
    sys.stdout = open(os.devnull, "w")
    try:
        fn(args, out)
    finally:
        sys.stdout.close()
        sys.stdout = saved


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
class Parser(argparse.ArgumentParser):
    """argparse with "did you mean" for unknown verbs, and usage errors as CliError (exit 2)."""

    def error(self, message: str):
        m = re.search(r"invalid choice: '([^']*)' \(choose from (.*)\)", message)
        if m:
            choices = re.findall(r"'?([\w-]+)'?", m.group(2))
            close = difflib.get_close_matches(m.group(1), choices, n=1)
            message += f"; did you mean {close[0]!r}?" if close else ""
        raise CliError("USAGE", f"{self.prog}: {message}", exit=USAGE, hint=f"{self.prog} --help")


def _common(json_only=False) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    g = p.add_argument_group("output")
    g.add_argument("--config", metavar="FILE", help="project file (default: $FLASHTOPIC_CONFIG, else flashtopic.yaml "
                                                    "in this folder or a parent)")
    g.add_argument("--json", action="store_true", help="print the result as one JSON object on stdout")
    g.add_argument("-q", "--quiet", action="store_true", help="no progress on stderr; errors only")
    g.add_argument("-v", "--verbose", action="store_true", help="more progress on stderr")
    g.add_argument("--debug", action="store_true", help="show tracebacks for unexpected errors")
    g.add_argument("--no-input", action="store_true", help="never prompt, even in a terminal")
    g.add_argument("--no-color", action="store_true", help="accepted for convention; output has no color")
    g.add_argument("--agent", action="store_true",
                   help="agent mode: --no-input --no-color --json (also FLASHTOPIC_AGENT=1)")
    return p


def _runs_arg(p):
    p.add_argument("runs", nargs="*", metavar="RUN", help="table sets (runs) from flashtopic.yaml (default: all)")


def _mutating(p, force_help="redo it even if it is up to date"):
    p.add_argument("-n", "--dry-run", action="store_true", help="show what would happen; change nothing")
    p.add_argument("-f", "--force", action="store_true", help=force_help)


def _paid(p):
    p.add_argument("-y", "--yes", action="store_true", help="spend without asking (needed when there is no terminal)")
    p.add_argument("--budget", type=float, metavar="USD", help="raise the run's budget for this call")


def _limit(p, default=20):
    p.add_argument("--limit", type=int, default=default, metavar="N", help=f"show at most N rows (default {default})")


def _examples(*lines: str) -> str:
    return "examples:\n" + "\n".join(f"  {x}" for x in lines)


COMMANDS = {
    "init": ("write a starter flashtopic.yaml", "Write flashtopic.yaml in this folder, guessing the answer fields "
             "from the first row of --data.",
             ["flashtopic vocab init --data data/docs.jsonl", "flashtopic vocab init --data docs.jsonl --run breakfast --dry-run"]),
    "config": ("show the settings each run uses", "Settings after precedence: flags, FLASHTOPIC_* variables, the "
               "run's entry, defaults, built-in values. Read-only.",
               ["flashtopic vocab config", "flashtopic vocab config breakfast --json"]),
    "status": ("stages, gates, spend and the next command", "Which stages are done, stale or missing; each gate "
               "with the hash to approve; what the run has spent; the next command. Read-only.",
               ["flashtopic vocab status", "flashtopic vocab status breakfast --json"]),
    "curate": ("apply the curation rules to the answers (free)", "Apply the curation file's rules: write "
               "<out>/dataset.jsonl and dataset_manifest.csv. A rule's `only:` names runs, by run name or "
               "output folder name. Skips runs without curation.",
               ["flashtopic vocab curate", "flashtopic vocab curate breakfast --dry-run"]),
    "sweep": ("sample answers, sweep entities and tag n-grams (paid)", "LLM entity sweep and n-gram tags of each "
              "group's first sweep.per_group answers. Cached: a rerun pays only for new answers. Needs --yes "
              "without a terminal; refuses past the budget (exit 5).",
              ["flashtopic vocab sweep breakfast --dry-run", "flashtopic vocab sweep breakfast --yes"]),
    "plan": ("propose plan.yaml and its 'same' groups (paid), then stop", "An LLM proposes the table plan and which "
             "labels name the same thing, once; then the run stops at the plan gate. Review or edit plan.yaml, "
             "then approve it.",
             ["flashtopic vocab plan breakfast --dry-run", "flashtopic vocab plan breakfast --yes",
              "flashtopic vocab plan breakfast --replan --yes   # throw the plan away and propose a new one"]),
    "approve": ("approve the plan or the tables (for people, not agents)", "Record that you reviewed a gate. "
                "--confirm takes the 8-character hash `status` shows, so an approval covers exactly the files "
                "you looked at.",
                ["flashtopic vocab status breakfast", "flashtopic vocab approve plan breakfast --confirm 3fa9c2e1",
                 "flashtopic vocab approve tables breakfast --confirm 0b7d1e44"]),
    "build": ("vocabulary, tables and audit from the approved plan (free)", "Build vocab.yaml, kw_tables.csv, "
              "audit.csv and precision_sample.csv from the approved plan. Never calls an LLM. Exit 3 if the plan "
              "is unapproved or changed since approval. The previous outputs go to .history/<n>/ first.",
              ["flashtopic vocab build breakfast", "flashtopic vocab build --dry-run"]),
    "draft": ("write the vocabulary file once, from the approved plan (free)", "Draft a regex per label from the "
              "approved plan and the sweep, and write them to the run's vocab file. If that file exists it is never "
              "touched: draft then lists the labels a fresh draft has that it doesn't.",
              ["flashtopic vocab draft breakfast",
               "flashtopic vocab draft breakfast --from-build   # start from the vocab.yaml of an earlier `build`"]),
    "count": ("tables and audit from the vocabulary file and the answers (free)", "Count the vocabulary file on the "
              "answers: kw_tables.csv, audit.csv, precision_sample.csv, and tables.json, which names the regexes and "
              "answers used. Reads neither the sweep nor the plan's regexes (only which tables are stances, for "
              "the audit). --release counts a frozen version instead, into <out>/releases/v<N>/, and refuses "
              "answers other than the release's unless --force. The previous outputs go to .history/<n>/ first.",
              ["flashtopic vocab count breakfast", "flashtopic vocab count breakfast --release 2"]),
    "merge": ("merge labels, or rename one, in the vocabulary file (free)", "Merge labels of one table into the first: "
              "all their patterns and examples, under its name or --name. The old names are kept in `was`. The rest of "
              "the file, comments included, stays as it is.",
              ["flashtopic vocab merge breakfast 'Foods: Oatmeal' Porridge 'Rolled oats'",
               "flashtopic vocab merge breakfast 'Foods: Oatmeal' --name 'Oatmeal and porridge'   # a rename"]),
    "release": ("freeze the reviewed vocabulary as a numbered version (for people, not agents)", "Write "
                "<releases>/<run>/v<N>.yaml: every regex, with its hash and the commit it came from. Needs an up-to-date "
                "count, no check failures and a committed vocab file. This is the approval of the tables; --confirm "
                "takes the 8-character hash `status` shows.",
                ["flashtopic vocab release breakfast --confirm 3fa9c2e1 --changes 'Porridge merged into Oatmeal'",
                 "flashtopic vocab release breakfast --confirm 3fa9c2e1 --dry-run"]),
    "releases": ("list the releases and check that none was edited (read-only)", "Each release's date, size, hash and "
                 "note. Exit 4 if a file no longer matches its own hash.",
                 ["flashtopic vocab releases", "flashtopic vocab releases breakfast --json"]),
    "check": ("failing examples, lints and low precision (read-only)", "Summarise audit.csv (and precision.csv "
              "after judge). Exit 4 if a kind in check.fail_on fails. With several runs, also compares their "
              "vocabularies.",
              ["flashtopic vocab check breakfast", "flashtopic vocab check --json --limit 50"]),
    "show": ("one label: regex, audit, matches, verdicts (read-only)", "Everything about one label: its regex and "
             "note, audit rows, sample matches in their answers, words near a match, judge verdicts, and with "
             "--cue the answers the cue finds but the label misses. Answer text is data written by models.",
             ["flashtopic vocab show breakfast --label 'Foods: Oatmeal'",
              "flashtopic vocab show breakfast --label Oatmeal --cue 'oat meal'"]),
    "judge": ("LLM check of each label's sampled matches (paid for api)", "An LLM reads each label's sampled "
              "matches and says whether they mean the label → precision_judged.csv and precision.csv. Paid "
              "with judge.backend api; claude-cli runs the local `claude` command.",
              ["flashtopic vocab judge breakfast --dry-run", "flashtopic vocab judge breakfast --yes"]),
    "diff": ("regex and share changes since an earlier build (read-only)", "Compare the current build with a "
             "snapshot in .history (default: the last): labels added, removed or with a new regex, and the "
             "largest share changes.",
             ["flashtopic vocab diff breakfast", "flashtopic vocab diff breakfast --since 1 --json",
              "flashtopic vocab diff breakfast --release 2   # the edits since v2, on the same answers"]),
    "site": ("the page of approved tables (free)", "Write the page for site.runs. Exit 3 if a run's tables are "
             "not approved.", ["flashtopic vocab site --dry-run", "flashtopic vocab site"]),
    "run": ("every stage up to the next gate", "Curate, sweep and plan; stop at the plan gate (exit 3) until it is "
            "approved; then build and judge, and stop at the tables gate. Paid steps need --yes without a terminal.",
            ["flashtopic vocab run breakfast --dry-run", "flashtopic vocab run breakfast --yes"]),
}


def add_parser(sub) -> None:
    """Add ``vocab`` and its verbs to the root parser's subparsers."""
    common = _common()
    v = sub.add_parser("vocab", help="keyword tables from a project folder's flashtopic.yaml",
                       description="Keyword tables per run: curate → sweep → plan → [approve plan] → draft, then edit the "
                                   "vocabulary file: count → check → judge → [release] → site. `status` says what to "
                                   "run next. Without a `vocab` file setting, build and approve tables take the place "
                                   "of draft, count and release.",
                       epilog=_examples("flashtopic vocab status", "flashtopic vocab run breakfast --yes",
                                        "flashtopic help exit-codes"),
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    verbs = v.add_subparsers(dest="verb", metavar="VERB", parser_class=Parser)
    verbs.required = True

    def verb(name, fn):
        short, desc, ex = COMMANDS[name]
        p = verbs.add_parser(name, help=short, description=desc, epilog=_examples(*ex), parents=[common],
                             formatter_class=argparse.RawDescriptionHelpFormatter)
        p.set_defaults(func=fn)
        return p

    p = verb("init", cmd_init)
    p.add_argument("--data", metavar="FILE", help="a JSONL file of answers to guess the fields from")
    p.add_argument("--run", metavar="NAME", help="the first run's name (default: main)")
    _mutating(p, "overwrite an existing flashtopic.yaml")
    _runs_arg(verb("config", cmd_config))
    _runs_arg(verb("status", cmd_status))
    p = verb("curate", cmd_curate)
    _runs_arg(p), _mutating(p)
    p = verb("sweep", cmd_sweep)
    _runs_arg(p), _mutating(p, "sweep even if the stage is up to date (cached answers stay free)"), _paid(p)
    p = verb("plan", cmd_plan)
    _runs_arg(p), _mutating(p), _paid(p)
    p.add_argument("--replan", action="store_true", help="propose a new plan even if plan.yaml exists (paid)")
    p.add_argument("--resame", action="store_true", help="propose the 'same' groups again (paid)")
    p = verb("approve", cmd_approve)
    p.add_argument("gate", choices=["plan", "tables"], help="what to approve")
    p.add_argument("run", metavar="RUN", help="the run")
    p.add_argument("--confirm", required=True, metavar="HASH8", help="the hash `flashtopic vocab status RUN` shows")
    p.add_argument("-n", "--dry-run", action="store_true", help="check --confirm; approve nothing")
    p = verb("build", cmd_build)
    _runs_arg(p), _mutating(p, "rebuild even if up to date")
    p = verb("draft", cmd_draft)
    _runs_arg(p), _limit(p)
    p.add_argument("--from-build", action="store_true", help="copy the vocab.yaml of an earlier `build` instead of drafting")
    p.add_argument("-n", "--dry-run", action="store_true", help="show what would happen; change nothing")
    p = verb("count", cmd_count)
    _runs_arg(p), _mutating(p, "count again even if up to date")
    p.add_argument("--release", type=int, metavar="N", help="count release v<N> instead of the vocabulary file")
    p = verb("merge", cmd_merge)
    p.add_argument("run", metavar="RUN", help="the run")
    p.add_argument("label", metavar="LABEL", help="'Table: Label', the one to keep")
    p.add_argument("labels", nargs="*", metavar="OTHER", help="labels of the same table to merge into it")
    p.add_argument("--name", help="the merged label's name (default: LABEL's)")
    p.add_argument("-n", "--dry-run", action="store_true", help="show the merged label; write nothing")
    p = verb("release", cmd_release)
    p.add_argument("run", metavar="RUN", help="the run")
    p.add_argument("--confirm", required=True, metavar="HASH8", help="the hash `flashtopic vocab status RUN` shows")
    p.add_argument("--changes", metavar="TEXT", help="a line or two on what changed since the last version")
    p.add_argument("-n", "--dry-run", action="store_true", help="check everything; write nothing")
    _runs_arg(verb("releases", cmd_releases))
    p = verb("check", cmd_check)
    _runs_arg(p), _limit(p)
    p = verb("show", cmd_show)
    p.add_argument("run", metavar="RUN", help="the run")
    p.add_argument("--label", required=True, help="'Table: Label', or a label name unique across tables")
    p.add_argument("--cue", metavar="REGEX", help="also list answers this regex finds that the label misses")
    _limit(p, 5)
    p = verb("judge", cmd_judge)
    _runs_arg(p), _mutating(p), _paid(p), _limit(p)
    p = verb("diff", cmd_diff)
    p.add_argument("run", metavar="RUN", help="the run")
    p.add_argument("--since", type=int, metavar="N", help="compare with snapshot N in .history (default: the last)")
    p.add_argument("--release", type=int, metavar="N", help="compare the vocabulary file with release v<N>")
    _limit(p)
    p = verb("site", cmd_site)
    _mutating(p, "accepted for symmetry; the page is always rewritten")
    p = verb("run", cmd_run)
    _runs_arg(p), _mutating(p), _paid(p), _limit(p)


def out_from(args) -> Out:
    agent = getattr(args, "agent", False) or os.environ.get("FLASHTOPIC_AGENT", "") not in ("", "0")
    return Out(json=getattr(args, "json", False) or agent, quiet=getattr(args, "quiet", False),
               verbose=getattr(args, "verbose", False), debug=getattr(args, "debug", False),
               no_input=getattr(args, "no_input", False) or agent)


def emit_error(e: CliError, *, as_json: bool) -> int:
    if as_json:
        err = {"code": e.code, "message": clean(e.message), "retryable": e.retryable, "hint": e.hint}
        if e.details is not None:
            err["details"] = clean(e.details)
        print(json.dumps({"error": err}, ensure_ascii=False, default=str), file=sys.stderr)
    else:
        print(f"error: {clean(e.message)}", file=sys.stderr)
        if e.hint:
            print(f"next: {e.hint}", file=sys.stderr)
    return e.exit


def run_command(args) -> int:
    from flashtopic.vocab.project import ConfigError

    out = out_from(args)
    try:
        return args.func(args, out)
    except CliError as e:
        return emit_error(e, as_json=out.json)
    except ConfigError as e:
        return emit_error(CliError("BAD_CONFIG", "; ".join(e.problems), exit=CONFIG, details=e.problems), as_json=out.json)
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        return OK
    except Exception as e:  # noqa: BLE001 - one line by default, the traceback under --debug
        if out.debug:
            traceback.print_exc()
        return emit_error(CliError("INTERNAL", f"{type(e).__name__}: {e}" + ("" if out.debug else " (--debug shows the traceback)")),
                          as_json=out.json)
