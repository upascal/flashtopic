"""`flashtopic vocab`: the whole flow on synthetic breakfast answers, offline.

The three paid steps are replaced by fakes that write what the real ones would (the sweep's
caches, the proposed plan, the judge's verdicts), so every command runs for real around them.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from flashtopic.cli import main

ROOT = Path(__file__).parents[1]
MODEL = "anthropic/claude-haiku-4.5"  # priced, so estimates are real numbers


def _example():
    spec = importlib.util.spec_from_file_location("vocab_offline", ROOT / "examples" / "vocab_offline.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    return ex


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """A project folder with flashtopic.yaml and fakes for every paid call. Yields a call counter."""
    import copy

    from flashtopic.vocab import pipeline, precision
    from flashtopic.vocab.sweep import prompt_hash, response_model, sweep_system_prompt

    ex = _example()
    (tmp_path / "data").mkdir()
    with open(tmp_path / "data" / "docs.jsonl", "w") as f:
        for d, (g, t) in ex.ANSWERS.items():
            f.write(json.dumps({"doc_idx": d, "model": g, "text": t, "prompt": ex.PROMPT}) + "\n")
    cfg = {"defaults": {"corpus_topic": 'answers to "{prompt}"',
                        "sweep": {"model": MODEL, "per_group": 10}, "plan": {"model": MODEL},
                        "judge": {"model": MODEL, "per_label": 5},
                        "tables": {"per_group": 100, "min_docs": 1}, "budget": 5.0},
           "runs": {"breakfast": {"data": "data/docs.jsonl", "out": "out/breakfast"}},
           "site": {"title": "Breakfast", "runs": ["breakfast"], "out": "out/site"}}
    (tmp_path / "flashtopic.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("FLASHTOPIC_AGENT", raising=False)
    monkeypatch.setattr("flashtopic.llm.configure_llm", lambda **kw: None)
    calls = {"sweep": 0, "plan": 0, "same": 0, "judge": 0}

    def sweep_and_tag(sample, groups, *, corpus_topic, model, cache_dir, roles=(), tag_top=2000, **kw):
        from flashtopic.config import DEFAULT_ENTITY_CATEGORIES

        calls["sweep"] += 1
        roles = tuple(roles)
        phash = prompt_hash(sweep_system_prompt(corpus_topic=corpus_topic, categories=DEFAULT_ENTITY_CATEGORIES,
                                                roles=roles), response_model(DEFAULT_ENTITY_CATEGORIES, roles))
        ents = {d: [{"surface": s, "category": c, "canonical": k, "role": ""} for s, c, k in ex.SWEEP[d]] for d in sample}
        Path(cache_dir).mkdir(parents=True, exist_ok=True)  # as the real one does
        with open(Path(cache_dir) / "entities_raw.jsonl", "w") as f:
            for d, e in ents.items():
                f.write(json.dumps({"extractor": model, "prompt": phash, "doc_id": d, "entities": e}) + "\n")
        ex.TAGS.to_csv(Path(cache_dir) / "keyword_candidates.csv", index=False)
        (Path(cache_dir) / "ngram_tags.jsonl").write_text("")
        kw.get("log", print)(f"   {len(sample)} swept")  # the real one logs through log= too
        if kw.get("on_cost"):  # the real one reports each part as it finishes
            kw["on_cost"]("sweep", 0.10)
            kw["on_cost"]("tag", 0.02)
        return ents, ex.TAGS, 0.12

    def propose_plan(*a, **kw):
        calls["plan"] += 1
        p = copy.deepcopy(ex.PLAN)
        p.same = None
        return p, 0.30

    def propose_same(*a, **kw):
        calls["same"] += 1
        return [["Greek yogurt", "yogurt"]], 0.05

    def judge(sample, vocab, **kw):
        calls["judge"] += 1
        return sample.assign(verdict="yes", reason="fits"), 0.02

    monkeypatch.setattr(pipeline, "sweep_and_tag", sweep_and_tag)
    monkeypatch.setattr(pipeline, "run_propose_plan", propose_plan)
    monkeypatch.setattr(pipeline, "run_propose_same", propose_same)
    monkeypatch.setattr(precision, "run_judge_precision", judge)
    return calls


def cli(capsys, *args):
    """Run `flashtopic vocab ...`; return (exit code, stdout, stderr)."""
    rc = main(["vocab", *args])
    o = capsys.readouterr()
    return rc, o.out, o.err


def js(capsys, *args):
    rc, out, err = cli(capsys, *args, "--json")
    return rc, (json.loads(out) if out.strip() else None), err


def _hash8(capsys, gate):
    return js(capsys, "status", "breakfast")[1]["runs"][0]["gates"][gate]["hash8"]


def test_whole_flow_stops_at_each_gate_and_only_people_open_them(proj, capsys):
    rc, d, err = js(capsys, "run", "--yes")
    assert rc == 3 and "GATE_NOT_APPROVED" in err, err  # proposed the plan, then stopped
    assert proj == {"sweep": 1, "plan": 1, "same": 1, "judge": 0}
    assert d["runs"][0]["steps"] == ["sweep", "plan"] and d["runs"][0]["stopped_at"] == "plan"
    st = js(capsys, "status")[1]["runs"][0]
    h8 = st["gates"]["plan"]["hash8"]
    assert st["next"] == f"flashtopic vocab approve plan breakfast --confirm {h8}" and st["spent"] == pytest.approx(0.47)

    rc, _, err = cli(capsys, "build", "breakfast")
    assert rc == 3 and "plan is not approved" in err
    rc, _, err = cli(capsys, "approve", "plan", "breakfast", "--confirm", "deadbeef")
    assert rc == 2 and "does not match" in err
    assert cli(capsys, "approve", "plan", "breakfast", "--confirm", h8)[0] == 0

    rc, d, _ = js(capsys, "run", "--yes")
    assert rc == 3 and d["runs"][0]["steps"] == ["build", "judge"] and d["runs"][0]["stopped_at"] == "tables"
    assert proj["judge"] == 1 and proj["plan"] == 1  # nothing paid twice
    k = pd.read_csv("out/breakfast/kw_tables.csv")
    assert k[(k.group == "All") & (k.label == "Greek yogurt")].share.item() == 0.375

    rc, _, err = cli(capsys, "site")
    assert rc == 3 and "tables" in err
    assert cli(capsys, "approve", "tables", "breakfast", "--confirm", _hash8(capsys, "tables"))[0] == 0
    rc, d, _ = js(capsys, "run")
    assert rc == 0 and d["runs"][0]["steps"] == [] and d["runs"][0]["stopped_at"] is None
    rc, d, _ = js(capsys, "site")
    assert rc == 0 and Path(d["path"]).exists()
    assert js(capsys, "status")[1]["runs"][0]["next"] is None


def test_editing_the_plan_needs_a_new_approval_and_diff_shows_it(proj, capsys):
    js(capsys, "run", "--yes")
    cli(capsys, "approve", "plan", "breakfast", "--confirm", _hash8(capsys, "plan"))
    assert cli(capsys, "build")[0] == 0
    rc, d, _ = js(capsys, "build")
    assert rc == 0 and d["runs"][0]["status"] == "up_to_date"  # idempotent

    plan = yaml.safe_load(Path("out/breakfast/plan.yaml").read_text())
    axis = next(a for a in plan["axes"] if a["name"] == "Health framing")
    axis["include"] = ["high in protein"]
    Path("out/breakfast/plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    rc, _, err = cli(capsys, "build")
    assert rc == 3 and "changed since it was approved" in err
    cli(capsys, "approve", "plan", "breakfast", "--confirm", _hash8(capsys, "plan"))
    rc, d, _ = js(capsys, "build")
    assert rc == 0 and d["runs"][0]["history"].endswith(".history/1")
    rc, d, _ = js(capsys, "diff", "breakfast")
    assert rc == 0 and "Health framing: high in fiber" in d["labels"]["removed"]


def test_json_stdout_is_only_json_and_progress_goes_to_stderr(proj, capsys):
    rc, out, err = cli(capsys, "sweep", "--yes", "--json")
    assert rc == 0 and json.loads(out)["runs"][0]["status"] == "swept"
    assert out.count("\n") == 1 and "8 swept" in err
    rc, out, err = cli(capsys, "plan", "--yes", "--json")
    json.loads(out)
    assert "1. " in err and "3. plan proposed" in err
    rc, out, err = cli(capsys, "plan", "--yes", "--json", "--quiet")
    assert err == "" and json.loads(out)["runs"][0]["status"] == "up_to_date"


def test_paid_steps_need_yes_without_a_terminal(proj, capsys):
    rc, _, err = js(capsys, "sweep")
    e = json.loads(err)["error"]
    assert rc == 2 and e["code"] == "NEEDS_YES" and e["hint"] == "flashtopic vocab sweep breakfast --yes"
    assert proj["sweep"] == 0


def test_budget_refuses_past_the_limit(proj, capsys, monkeypatch):
    monkeypatch.setattr("flashtopic.cli.vocab._price", lambda *a: 9.0)
    rc, _, err = js(capsys, "sweep", "--yes")
    e = json.loads(err)["error"]
    assert rc == 5 and e["code"] == "OVER_BUDGET" and "--budget" in e["hint"] and proj["sweep"] == 0
    assert cli(capsys, "sweep", "--yes", "--budget", "50")[0] == 0 and proj["sweep"] == 1


def test_unknown_price_is_never_free(proj, capsys, monkeypatch):
    monkeypatch.setenv("FLASHTOPIC_SWEEP__MODEL", "some/unpriced-model")
    rc, d, _ = js(capsys, "sweep", "--dry-run")
    assert rc == 0 and d["runs"][0]["estimate_usd"] is None
    # with a budget set, an unpriced step can't be checked against it: refused, even with --yes
    rc, _, err = js(capsys, "sweep", "--yes")
    e = json.loads(err)["error"]
    assert rc == 5 and e["code"] == "UNKNOWN_PRICE" and "--budget" in e["hint"] and proj["sweep"] == 0
    rc, _, err = cli(capsys, "sweep", "--budget", "5")  # an explicit cap, but still no yes
    assert rc == 2 and "unknown" in err and proj["sweep"] == 0
    assert cli(capsys, "sweep", "--budget", "5", "--yes")[0] == 0 and proj["sweep"] == 1


def test_dry_runs_change_nothing(proj, capsys):
    before = sorted(str(p) for p in Path(".").rglob("*"))
    for args in (["sweep", "--dry-run"], ["run", "--dry-run"], ["init", "--dry-run", "--force"]):
        assert cli(capsys, *args)[0] == 0, args
    assert sorted(str(p) for p in Path(".").rglob("*")) == before and proj["sweep"] == 0


@pytest.mark.parametrize("err, rc, retryable", [
    ("llm_call_failed: transient RateLimitError: slow down", 75, True),
    ("llm_call_failed: transient APITimeoutError: Request timed out.", 75, True),
    ("llm_call_failed: Error code: 401 - invalid api key", 1, False),       # fails the same way again
    ("validation_failed: could not generate a separate list", 1, False),    # 'rate' inside words is no rate limit
])
def test_only_transient_failures_exit_75(proj, capsys, monkeypatch, err, rc, retryable):
    def broken(*a, **kw):
        raise RuntimeError(f"every sweep call failed; stopping before the n-gram tags; first: {err}")

    monkeypatch.setattr("flashtopic.vocab.pipeline.sweep_and_tag", broken)
    got, _, out = js(capsys, "sweep", "--yes")
    e = json.loads(out)["error"]
    assert got == rc and e["retryable"] is retryable
    assert e["code"] == ("LLM_RETRYABLE" if retryable else "LLM_FAILED")


def test_sweep_spend_is_kept_when_the_tagging_crashes(proj, capsys, monkeypatch):
    def sweep_then_crash(*a, on_cost=None, **kw):
        on_cost("sweep", 0.4)  # the sweep finished and paid
        raise RuntimeError("Event loop is closed")  # then the tagging failed

    monkeypatch.setattr("flashtopic.vocab.pipeline.sweep_and_tag", sweep_then_crash)
    rc, _, _ = js(capsys, "sweep", "--yes")
    assert rc != 0
    rows = [json.loads(x) for x in Path("out/breakfast/costs.jsonl").read_text().splitlines()]
    assert [(r["stage"], r["part"], r["cost"]) for r in rows] == [("sweep", "sweep", 0.4)]
    st = js(capsys, "status", "breakfast")[1]["runs"][0]
    assert st["spent"] == 0.4 and st["stages"]["sweep"]["status"] != "done"


def test_status_says_when_the_plan_stage_is_free(proj, capsys):
    import copy

    from flashtopic.vocab.plan import save_plan

    ex = _example()
    out = Path("out/breakfast")
    out.mkdir(parents=True)
    plan = copy.deepcopy(ex.PLAN)
    plan.same = None  # not proposed yet: `vocab plan` would pay for the 'same' groups
    save_plan(plan, out / "plan.yaml")
    assert js(capsys, "status", "breakfast")[1]["runs"][0]["stages"]["plan"]["free"] is False
    plan.same = []  # complete: reused as it is
    save_plan(plan, out / "plan.yaml")
    st = js(capsys, "status", "breakfast")[1]["runs"][0]
    assert st["stages"]["plan"]["free"] is True
    assert "plan.yaml exists: reused, $0" in cli(capsys, "status", "breakfast")[1]


def test_failure_message_marks_only_transient_errors():
    import httpx
    import openai

    from flashtopic.llm import failure_message, is_transient

    req = httpx.Request("POST", "https://example.test")
    resp = lambda code: httpx.Response(code, request=req)  # noqa: E731
    assert is_transient(failure_message(openai.APITimeoutError(request=req)))
    assert is_transient(failure_message(openai.RateLimitError("slow", response=resp(429), body=None)))
    assert is_transient(failure_message(openai.InternalServerError("oops", response=resp(500), body=None)))
    assert not is_transient(failure_message(openai.AuthenticationError("bad key", response=resp(401), body=None)))
    assert not is_transient(failure_message(None)) and not is_transient("validation_failed: x")


def test_failed_same_groups_keep_the_plan_stage_pending(proj, capsys, monkeypatch):
    from flashtopic.vocab.plan import PlanError

    def same_fails(*a, **kw):
        raise PlanError("LLM call failed (m): llm_call_failed: transient APITimeoutError: timed out", 0.01)

    js(capsys, "sweep", "--yes")
    monkeypatch.setattr("flashtopic.vocab.pipeline.run_propose_same", same_fails)
    rc, _, err = js(capsys, "plan", "--yes")
    e = json.loads(err.strip().splitlines()[-1])["error"]  # progress lines come first on stderr
    assert rc == 75 and "'same' groups failed" in e["message"] and e["hint"] == "flashtopic vocab plan breakfast"
    st = js(capsys, "status")[1]["runs"][0]
    assert st["stages"]["plan"]["status"] != "done" and st["next"] == "flashtopic vocab plan breakfast"
    monkeypatch.setattr("flashtopic.vocab.pipeline.run_propose_same", lambda *a, **kw: ([], 0.05))
    rc, d, _ = js(capsys, "plan", "--yes")  # the rerun proposes only the groups; the plan itself is kept
    assert rc == 0 and d["runs"][0]["status"] == "proposed" and proj["plan"] == 1


def test_failed_verdicts_keep_judge_pending_and_exit_nonzero(proj, capsys, monkeypatch):
    js(capsys, "run", "--yes")
    cli(capsys, "approve", "plan", "breakfast", "--confirm", _hash8(capsys, "plan"))
    cli(capsys, "build")

    def some_fail(sample, vocab, **kw):
        out = sample.assign(verdict="yes", reason="fits")
        out.loc[out.index[:2], ["verdict", "reason"]] = ["error", "llm_call_failed: transient RateLimitError: 429"]
        return out, 0.02

    monkeypatch.setattr("flashtopic.vocab.precision.run_judge_precision", some_fail)
    rc, d, err = js(capsys, "judge", "--yes")
    e = json.loads(err.strip().splitlines()[-1])["error"]
    assert rc == 75 and e["code"] == "PARTIAL" and d["runs"][0]["errors"] == 2
    assert js(capsys, "status")[1]["runs"][0]["stages"]["judge"]["status"] != "done"
    monkeypatch.setattr("flashtopic.vocab.precision.run_judge_precision",
                        lambda sample, vocab, **kw: (sample.assign(verdict="yes", reason="fits"), 0.0))
    rc, d, _ = js(capsys, "judge", "--yes")  # a plain rerun retries, no --force needed
    assert rc == 0 and d["runs"][0]["status"] == "judged"
    assert js(capsys, "status")[1]["runs"][0]["stages"]["judge"]["status"] == "done"


def test_a_failed_build_leaves_no_snapshot(proj, capsys):
    js(capsys, "run", "--yes")
    cli(capsys, "approve", "plan", "breakfast", "--confirm", _hash8(capsys, "plan"))
    assert cli(capsys, "build")[0] == 0
    plan = yaml.safe_load(Path("out/breakfast/plan.yaml").read_text())
    plan["axes"][0]["regex"] = {next(iter(plan["axes"][0].get("regex") or {"x": 0})): "(unclosed"}
    Path("out/breakfast/plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    before = sorted(p.name for p in Path("out/breakfast/.history").iterdir()) if Path("out/breakfast/.history").exists() else []
    assert cli(capsys, "build")[0] != 0
    after = sorted(p.name for p in Path("out/breakfast/.history").iterdir()) if Path("out/breakfast/.history").exists() else []
    assert after == before


def test_ignored_env_variables_are_named(proj, capsys, monkeypatch):
    monkeypatch.setenv("FLASHTOPIC_BUDGT", "1")
    rc, _, err = cli(capsys, "status")
    assert rc == 0 and "ignoring FLASHTOPIC_BUDGT" in err
    assert "ignoring" not in cli(capsys, "status", "-q")[2]


def test_check_show_and_their_errors(proj, capsys):
    js(capsys, "run", "--yes")
    cli(capsys, "approve", "plan", "breakfast", "--confirm", _hash8(capsys, "plan"))
    cli(capsys, "build")
    rc, d, _ = js(capsys, "check", "breakfast")
    assert rc == 0 and set(d["runs"][0]) >= {"failures", "warnings", "items", "total", "files"}
    rc, d, _ = js(capsys, "show", "breakfast", "--label", "greek yogurt", "--cue", "yog")
    assert rc == 0 and d["label"] == "Foods named: Greek yogurt" and d["matches"]
    assert all("\x1b" not in m["snippet"] for m in d["matches"])
    rc, _, err = js(capsys, "show", "breakfast", "--label", "Greek yoghurt pots")
    assert rc == 2 and "did you mean" in json.loads(err)["error"]["message"]
    rc, _, err = cli(capsys, "status", "breakfst")
    assert rc == 2 and "did you mean 'breakfast'" in err

    # a failing example in plan.yaml makes check exit 4
    plan = yaml.safe_load(Path("out/breakfast/plan.yaml").read_text())
    axis = next(a for a in plan["axes"] if a["name"] == "Health framing")
    axis["regex"] = {"high in protein": {"regex": r"high in protein", "must_match": ["protein-rich"]}}
    Path("out/breakfast/plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    # a regex fix keeps the plan approved (the tables gate covers it), but rebuilds
    assert js(capsys, "status")[1]["runs"][0]["gates"]["plan"]["status"] == "approved"
    rc, d, _ = js(capsys, "build")
    assert rc == 0 and d["runs"][0]["status"] == "built"
    rc, d, err = js(capsys, "check")
    assert rc == 4 and d["runs"][0]["failures"] == {"must_match": 1}
    assert json.loads(err)["error"]["code"] == "CHECK_FAILED"


def test_agent_mode_is_json_and_no_input(proj, capsys, monkeypatch):
    monkeypatch.setenv("FLASHTOPIC_AGENT", "1")
    rc, out, err = cli(capsys, "status")
    assert rc == 0 and json.loads(out)["runs"][0]["run"] == "breakfast"
    rc, out, err = cli(capsys, "bogus-verb")
    assert rc == 2 and json.loads(err)["error"]["code"] == "USAGE"


def test_bad_config_exits_78_with_every_problem(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "flashtopic.yaml").write_text(yaml.safe_dump({"runs": {"a": {"out": "o"}}, "defualts": {}}))
    rc, _, err = js(capsys, "status")
    e = json.loads(err)["error"]
    assert rc == 78 and e["code"] == "BAD_CONFIG" and len(e["details"]) == 2


def test_init_guesses_fields_and_refuses_to_overwrite(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.jsonl").write_text(json.dumps({"response_id": "r1", "answer": "x", "model": "M", "question": "q"}) + "\n")
    rc, d, _ = js(capsys, "init", "--data", "a.jsonl", "--run", "q1")
    assert rc == 0 and d["config"]["defaults"]["fields"] == {"id": "response_id", "text": "answer", "group": "model",
                                                             "prompt": "question"}
    assert yaml.safe_load(Path("flashtopic.yaml").read_text())["table_sets"]["q1"]["data"] == "a.jsonl"
    rc, _, err = cli(capsys, "init")
    assert rc == 1 and "--force" in err


def test_help_has_examples_and_exit_codes(capsys):
    from flashtopic.cli.vocab import COMMANDS

    for verb in COMMANDS:
        with pytest.raises(SystemExit) as e:
            main(["vocab", verb, "--help"])
        out = capsys.readouterr().out
        assert e.value.code == 0 and "examples:" in out and f"flashtopic vocab {verb}" in out, verb
    assert main(["help", "exit-codes"]) == 0
    out = capsys.readouterr().out
    for code in ("0 ", "2 ", "3 ", "4 ", "5 ", "75 ", "78 "):
        assert f"\n  {code}" in out
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and capsys.readouterr().out.startswith("flashtopic ")


def test_startup_imports_stay_light():
    code = "import sys, flashtopic.cli; print(sorted(m for m in ('numpy', 'pandas', 'openai') if m in sys.modules))"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={"PYTHONPATH": str(ROOT / "src"), "PATH": ""})
    assert res.returncode == 0 and res.stdout.strip() == "[]", res.stderr


def test_skill_install_is_idempotent_and_keeps_local_edits(tmp_path, capsys, monkeypatch):
    from flashtopic.cli.skill import packaged

    monkeypatch.chdir(tmp_path)
    names = list(packaged())
    assert {"flashtopic-vocab", "flashtopic-vocab-fix", "flashtopic-vocab-plan-review"} <= set(names)
    for n in names:  # every skill has a name and a description an agent can match on
        head = (packaged()[n] / "SKILL.md").read_text().split("\n---", 1)[0]
        assert f"name: {n}" in head and "description: " in head

    assert main(["skill", "install", "--dry-run"]) == 0 and not Path(".claude").exists()
    capsys.readouterr()
    assert main(["skill", "install", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert {s["status"] for s in d["skills"]} == {"installed"}
    installed = Path(".claude/skills/flashtopic-vocab/SKILL.md")
    assert installed.read_text() == (packaged()["flashtopic-vocab"] / "SKILL.md").read_text()
    assert main(["skill", "install", "--json"]) == 0
    assert {s["status"] for s in json.loads(capsys.readouterr().out)["skills"]} == {"up_to_date"}

    installed.write_text(installed.read_text() + "\nlocal note\n")
    assert main(["skill", "install", "--json"]) == 1
    o = capsys.readouterr()
    err = json.loads(o.err)["error"]
    assert err["code"] == "LOCAL_CHANGES" and "--force" in err["hint"] and "local note" in installed.read_text()
    assert main(["skill", "install", "flashtopic-vocab", "--force"]) == 0
    assert "local note" not in installed.read_text()
    capsys.readouterr()

    assert main(["skill", "install", "flashtopic-vocb"]) == 2
    assert "did you mean 'flashtopic-vocab'" in capsys.readouterr().err


def test_skill_install_never_writes_through_a_link(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "flashtopic-vocab").symlink_to(tmp_path / "elsewhere")
    assert main(["skill", "install", "flashtopic-vocab", "--dest", "d", "--json"]) == 1
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "UNSAFE_PATH"
    assert not any((tmp_path / "elsewhere").iterdir())


def test_skills_name_only_real_commands_and_flags():
    """The skills are instructions to agents: every `flashtopic ...` command they show must parse."""
    import re
    import shlex

    from flashtopic.cli import build_parser
    from flashtopic.cli.skill import packaged

    parser = build_parser()
    for name, folder in packaged().items():
        text = (folder / "SKILL.md").read_text()
        for line in re.findall(r"`(flashtopic [^`]+)`", text) + re.findall(r"^(flashtopic .+)$", text, re.M):
            line = line.split("#")[0].strip()
            argv = [a.replace("RUN", "r").replace("REGEX", "x") for a in shlex.split(line)[1:]]
            if len(argv) < 2 or argv[-1] in ("approve", "release", "merge"):  # prose mentions of a command, not calls
                continue
            try:
                parser.parse_args(argv)
            except SystemExit as e:  # --help exits 0
                assert e.code == 0, (name, line)
            except Exception as e:  # noqa: BLE001
                raise AssertionError(f"{name}: {line!r} does not parse: {e}") from e


def test_curation_only_names_a_run_or_its_folder(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [{"doc_idx": i, "model": m, "text": f"answer {i}", "prompt": "q", "created_on": f"2026-01-0{1 + i % 3}"}
            for i, m in enumerate(["a", "b"] * 6)]
    Path("docs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path("curation.yaml").write_text(yaml.safe_dump({"first_n": 4, "rules": [
        {"reason": "day one, folder rule", "day": "2026-01-01", "only": ["folder_q"]},
        {"reason": "day two, other run", "day": "2026-01-02", "only": ["other"]}]}))
    Path("flashtopic.yaml").write_text(yaml.safe_dump({
        "defaults": {"curation": "curation.yaml", "fields": {"time": "created_on"}},
        "runs": {"q": {"data": "docs.jsonl", "out": "out/folder_q"}}}))
    rc, out, _ = cli(capsys, "curate", "--json")
    kept = [json.loads(x) for x in Path("out/folder_q/dataset.jsonl").read_text().splitlines()]
    assert rc == 0 and len(kept) == 8 and not any(r["created_on"] == "2026-01-01" for r in kept)

    # one name instead of a list works the same; anything else is a config error, not a crash
    Path("curation.yaml").write_text(yaml.safe_dump({"first_n": 4, "rules": [
        {"reason": "day one, folder rule", "day": "2026-01-01", "only": "folder_q"}]}))
    rc, _, _ = cli(capsys, "curate", "--force")
    kept = [json.loads(x) for x in Path("out/folder_q/dataset.jsonl").read_text().splitlines()]
    assert rc == 0 and not any(r["created_on"] == "2026-01-01" for r in kept)
    Path("curation.yaml").write_text(yaml.safe_dump({"rules": [{"reason": "r", "day": "2026-01-01", "only": 3}]}))
    rc, _, err = cli(capsys, "curate", "--force")
    assert rc == 78 and "only must be a name or a list" in err
