"""flashtopic.vocab.project: config precedence, validation, stage state, gates, budget, history."""

import json

import pytest
import yaml

from flashtopic.vocab.project import (
    BudgetError,
    ConfigError,
    GateError,
    atomic_write,
    find_config,
    load_project,
)


def _project(tmp_path, cfg=None, *, overrides=None, env=None):
    (tmp_path / "docs.jsonl").write_text('{"doc_idx": 0, "model": "A", "text": "x", "prompt": "p"}\n')
    cfg = cfg if cfg is not None else {
        "defaults": {"sweep": {"model": "sweep-m"}, "plan": {"model": "plan-m"}, "budget": 1.0},
        "runs": {"main": {"data": "docs.jsonl", "out": "out/main"}},
    }
    (tmp_path / "flashtopic.yaml").write_text(yaml.safe_dump(cfg))
    return load_project(cwd=tmp_path, overrides=overrides, env=env or {})


def test_precedence_flags_env_run_defaults_builtin(tmp_path):
    cfg = {"defaults": {"sweep": {"model": "d", "per_group": 30}, "budget": 1.0},
           "runs": {"a": {"data": "docs.jsonl", "out": "out/a", "sweep": {"model": "run"}},
                    "b": {"data": "docs.jsonl", "out": "out/b"}}}
    p = _project(tmp_path, cfg)
    a, b = p.runs["a"].settings, p.runs["b"].settings
    assert a["sweep"] == {"model": "run", "roles": [], "per_group": 30, "tag_top": 2000}  # run > defaults > built-in
    assert b["sweep"]["model"] == "d"
    p = _project(tmp_path, cfg, env={"FLASHTOPIC_SWEEP__MODEL": "env", "FLASHTOPIC_BUDGET": "5"})
    assert p.runs["a"].settings["sweep"]["model"] == "env" and p.runs["a"].budget == 5.0
    p = _project(tmp_path, cfg, env={"FLASHTOPIC_SWEEP__MODEL": "env"}, overrides={"sweep.model": "flag"})
    assert p.runs["a"].settings["sweep"]["model"] == "flag"
    assert p.runs["a"].out == tmp_path.resolve() / "out/a"  # relative to the project file


def test_find_config_explicit_env_then_parents(tmp_path):
    proj, lone = tmp_path / "proj", tmp_path / "lone"
    deep = proj / "x" / "y"
    deep.mkdir(parents=True)
    lone.mkdir()
    (proj / "flashtopic.yaml").write_text("{}")
    assert find_config(cwd=deep, env={}) == proj.resolve() / "flashtopic.yaml"
    assert str(find_config(cwd=deep, env={"FLASHTOPIC_CONFIG": "/e.yaml"})) == "/e.yaml"
    assert str(find_config("given.yaml", cwd=deep, env={"FLASHTOPIC_CONFIG": "/e.yaml"})) == "given.yaml"
    if not any((d / "flashtopic.yaml").exists() for d in lone.resolve().parents):
        assert find_config(cwd=lone, env={}) is None


def test_validation_reports_every_problem_at_once(tmp_path):
    cfg = {"defualts": {}, "defaults": {"sweep": {"modle": "x"}, "key_env": "sk-or-v1-abc", "budget": "lots"},
           "runs": {"a": {"data": "missing.jsonl", "out": "o", "judge": None}, "b": {"out": "o"}},
           "site": {"runs": ["a", "c"], "colour": "red"}}
    with pytest.raises(ConfigError) as e:
        _project(tmp_path, cfg)
    text = "\n".join(e.value.problems)
    for want in ["unknown top-level key 'defualts' (did you mean 'defaults'?)",
                 "unknown key defaults.sweep.modle (did you mean 'model'?)",
                 "runs.b has no 'data'", "missing.jsonl does not exist", "judge must be a mapping",
                 "site.runs: no run 'c'", "unknown key site.colour"]:
        assert want in text, want
    cfg["runs"]["a"].pop("judge")
    with pytest.raises(ConfigError) as e:
        _project(tmp_path, cfg)
    text = "\n".join(e.value.problems)
    assert "key_env must be the NAME of an environment variable" in text and ", not a key" in text
    assert "budget must be a number" in text


def test_unknown_env_setting_and_missing_or_bad_file(tmp_path):
    with pytest.raises(ConfigError, match="unknown key environment.sweeep"):
        _project(tmp_path, env={"FLASHTOPIC_SWEEEP__MODEL": "x"})
    # another tool's variable with our prefix is not a setting
    assert _project(tmp_path, env={"FLASHTOPIC_SRC": "elsewhere/src"}).runs["main"].settings["sweep"]
    p = _project(tmp_path, env={"FLASHTOPIC_CONFIG": str(tmp_path / "flashtopic.yaml"), "FLASHTOPIC_AGENT": "1"})
    assert list(p.runs) == ["main"]  # reserved variables are not settings
    with pytest.raises(ConfigError, match="does not exist"):
        load_project(tmp_path / "nope.yaml", env={})
    (tmp_path / "bad.yaml").write_text("runs: [unclosed")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_project(tmp_path / "bad.yaml", env={})


def test_select_unknown_run_suggests(tmp_path):
    p = _project(tmp_path)
    assert [r.name for r in p.select()] == ["main"]
    with pytest.raises(ConfigError, match="no run 'mian' \\(did you mean 'main'\\?\\)"):
        p.select(["mian"])


def test_require_names_model_key_and_dataset(tmp_path):
    (tmp_path / "cur.yaml").write_text("rules: []")
    p = _project(tmp_path, {"defaults": {"judge": {"backend": "claude-cli"}, "curation": "cur.yaml"},
                            "runs": {"main": {"data": "docs.jsonl", "out": "out"}}})
    run = p.runs["main"]
    with pytest.raises(ConfigError) as e:
        p.require(run, "sweep", env={})
    text = "\n".join(e.value.problems)
    assert "sweep.model is not set" in text and "OPENROUTER_API_KEY is not set" in text
    assert "dataset.jsonl does not exist (run curate first)" in text
    p.require(run, "judge", env={})  # claude-cli needs neither a model nor a key
    p.require(run, "curate", env={})


def test_stage_state_chains_and_goes_stale(tmp_path):
    p = _project(tmp_path)
    run = p.runs["main"]
    assert p.stage_status(run, "sweep") == "missing"
    p.mark_done(run, "sweep", cost=0.1)
    p.mark_done(run, "plan", cost=0.2)
    (run.out / "plan.yaml").write_text("axes: []\n")
    p.mark_done(run, "build")
    assert [p.stage_status(run, s) for s in ("sweep", "plan", "build")] == ["done"] * 3
    (run.out / "plan.yaml").write_text("axes: [edited]\n")  # a hand edit: only the build is stale
    assert [p.stage_status(run, s) for s in ("sweep", "plan", "build")] == ["done", "done", "stale"]
    p.mark_done(run, "build")
    (tmp_path / "docs.jsonl").write_text('{"doc_idx": 1, "model": "B", "text": "y", "prompt": "p"}\n')
    assert [p.stage_status(run, s) for s in ("sweep", "plan", "build")] == ["stale"] * 3  # new data: all of it
    p2 = _project(tmp_path, overrides={"plan.model": "other"})
    assert [p2.stage_status(p2.runs["main"], s) for s in ("plan", "build")] == ["stale", "stale"]
    st = json.loads((run.out / "state.json").read_text())
    assert st["stages"]["sweep"]["cost"] == 0.1 and not list(run.out.glob(".state.json.*"))


def test_gates_approve_only_what_is_there(tmp_path):
    p = _project(tmp_path)
    run = p.runs["main"]
    assert p.gate_status(run, "plan") == ("missing", None)
    with pytest.raises(GateError, match="nothing to approve"):
        p.approve(run, "plan", "x")
    (run.out).mkdir(parents=True)
    (run.out / "plan.yaml").write_text("axes: []\n")
    status, h8 = p.gate_status(run, "plan")
    assert status == "unapproved" and len(h8) == 8
    with pytest.raises(GateError) as e:
        p.require_approved(run, "plan")
    assert e.value.hash8 == h8 and "is not approved" in str(e.value)
    with pytest.raises(GateError, match="does not match"):
        p.approve(run, "plan", "deadbeef")
    assert p.approve(run, "plan", h8.upper()) == h8
    p.require_approved(run, "plan")
    (run.out / "plan.yaml").write_text("axes: [edited]\n")
    assert p.gate_status(run, "plan")[0] == "changed"
    with pytest.raises(GateError, match="changed since it was approved"):
        p.require_approved(run, "plan")
    with pytest.raises(GateError, match="does not match"):
        p.approve(run, "plan", h8)  # the old hash no longer approves anything


def test_plan_gate_covers_the_design_not_the_regex_fixes(tmp_path):
    p = _project(tmp_path)
    run = p.runs["main"]
    run.out.mkdir(parents=True)
    plan = {"axes": [{"name": "Foods", "kind": "names", "covers": ["food"]}]}
    (run.out / "plan.yaml").write_text(yaml.safe_dump(plan))
    p.approve(run, "plan", p.gate_status(run, "plan")[1])
    built = p.inputs_hash(run, "build")
    plan["axes"][0]["regex"] = {"Oatmeal": {"regex": r"\boat ?meal\b", "must_not_match": ["oatmeal cookies"]}}
    (run.out / "plan.yaml").write_text("# why: cookies are not breakfast\n" + yaml.safe_dump(plan))
    assert p.gate_status(run, "plan")[0] == "approved"  # a regex fix keeps the plan approved
    assert p.inputs_hash(run, "build") != built  # but the build reruns
    plan["axes"][0]["covers"] = ["food", "drink"]
    (run.out / "plan.yaml").write_text(yaml.safe_dump(plan))
    assert p.gate_status(run, "plan")[0] == "changed"  # a design change needs a new approval
    (run.out / "plan.yaml").write_text("axes: [unclosed\n")
    assert p.gate_status(run, "plan")[0] == "changed"  # a broken file is never the approved plan


def test_budget_uses_the_ledger(tmp_path):
    p = _project(tmp_path)
    run = p.runs["main"]
    p.check_budget(run, 0.9)
    p.record_cost(run, "sweep", 0.6, model="sweep-m")
    p.record_cost(run, "plan", 0.0)  # free steps leave no line
    assert p.spent(run) == 0.6 and len((run.out / "costs.jsonl").read_text().splitlines()) == 1
    with pytest.raises(BudgetError) as e:
        p.check_budget(run, 0.5)
    assert (e.value.spent, e.value.estimate, e.value.budget) == (0.6, 0.5, 1.0)
    p.check_budget(run, 0.5, budget=2.0)
    p2 = _project(tmp_path, {"runs": {"main": {"data": "docs.jsonl", "out": "out/main"}}})
    p2.check_budget(p2.runs["main"], 1000.0)  # no budget, no limit


def test_snapshot_numbers_history(tmp_path):
    p = _project(tmp_path)
    run = p.runs["main"]
    assert p.snapshot(run) is None
    run.out.mkdir(parents=True)
    (run.out / "vocab.yaml").write_text("v1")
    (run.out / "kw_tables.csv").write_text("t1")
    first = p.snapshot(run)
    (run.out / "vocab.yaml").write_text("v2")
    second = p.snapshot(run)
    assert [h.name for h in p.history(run)] == ["1", "2"] and first.name == "1"
    assert (second / "vocab.yaml").read_text() == "v2" and not (second / "audit.csv").exists()


def test_status_walks_to_the_next_command(tmp_path):
    p = _project(tmp_path)
    run = p.runs["main"]
    nxt = lambda: p.status(run)["next"]  # noqa: E731
    assert nxt() == "flashtopic vocab sweep main" and "curate" not in p.status(run)["stages"]
    p.mark_done(run, "sweep")
    assert nxt() == "flashtopic vocab plan main"
    (run.out / "plan.yaml").write_text("axes: []\n")
    p.mark_done(run, "plan")
    h8 = p.gate_status(run, "plan")[1]
    assert nxt() == f"flashtopic vocab approve plan main --confirm {h8}"
    p.approve(run, "plan", h8)
    assert nxt() == "flashtopic vocab build main"
    for f in ("vocab.yaml", "kw_tables.csv"):
        (run.out / f).write_text("x")
    p.mark_done(run, "build")
    assert nxt() == "flashtopic vocab judge main"
    p.mark_done(run, "judge")
    t8 = p.gate_status(run, "tables")[1]
    assert nxt() == f"flashtopic vocab approve tables main --confirm {t8}"
    p.approve(run, "tables", t8)
    s = p.status(run)
    assert s["next"] is None and s["gates"]["tables"]["status"] == "approved" and s["budget"] == 1.0


def test_atomic_write_replaces_and_cleans_up(tmp_path):
    f = tmp_path / "a" / "s.json"
    atomic_write(f, "one")
    atomic_write(f, "two")
    assert f.read_text() == "two" and [x.name for x in f.parent.iterdir()] == ["s.json"]


def test_stage_hashes_cover_what_the_stage_reads(tmp_path):
    p = _project(tmp_path)
    run = p.runs["main"]
    build, curate = p.inputs_hash(run, "build"), p.inputs_hash(run, "curate")
    q = _project(tmp_path, overrides={"judge.per_label": 50, "tables.per_group": 30})
    r = q.runs["main"]
    assert q.inputs_hash(r, "build") != build  # precision_sample.csv size
    assert q.inputs_hash(r, "curate") != curate  # the default first_n


def test_foreign_env_variables_are_listed(tmp_path):
    p = _project(tmp_path, env={"FLASHTOPIC_SRC": "x", "FLASHTOPIC_BUDGT": "1", "FLASHTOPIC_AGENT": "1"})
    assert sorted(p.ignored_env) == ["FLASHTOPIC_BUDGT", "FLASHTOPIC_SRC"]
