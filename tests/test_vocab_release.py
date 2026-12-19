"""The edited vocabulary file: draft once, edit, count, merge, release, rebuild. Synthetic breakfasts."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest
import yaml
from test_vocab_cli import _hash8, cli, js, proj  # noqa: F401 - proj is a fixture

from flashtopic.vocab.edit import merge_in_file
from flashtopic.vocab.pipeline import count_vocabulary
from flashtopic.vocab.release import (
    ReleaseError,
    answers_hash,
    content_hash,
    git_source,
    list_releases,
    load_release,
    write_release,
)
from flashtopic.vocab.vocabulary import Vocabulary, load_vocabulary

VOCAB = Path("vocab/breakfast.yaml")
SOURCE = {"repo": "demo", "commit": "abc", "vocab": "vocab/breakfast.yaml"}


def git(*args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                    "-c", "core.hooksPath=/dev/null", *args], check=True, capture_output=True)


def _rel(capsys):
    return js(capsys, "status", "breakfast")[1]["runs"][0]["release"]


def _release(capsys, *more):
    return js(capsys, "release", "breakfast", "--confirm", _rel(capsys)["hash8"] or "none", *more)


@pytest.fixture
def drafted(proj, capsys):  # noqa: F811
    """The breakfast project with a vocabulary file, drafted from the approved plan, in git."""
    cfg = yaml.safe_load(Path("flashtopic.yaml").read_text())
    cfg["defaults"]["vocab"] = "vocab/{run}.yaml"
    Path("flashtopic.yaml").write_text(yaml.safe_dump(cfg))
    js(capsys, "run", "--yes")
    cli(capsys, "approve", "plan", "breakfast", "--confirm", _hash8(capsys, "plan"))
    st = js(capsys, "status")[1]["runs"][0]
    assert st["next"] == "flashtopic vocab draft breakfast" and st["release"]["status"] == "missing"
    assert cli(capsys, "draft")[0] == 0
    Path(".gitignore").write_text("out/\n")
    git("init", "-q")
    git("add", "vocab")
    git("commit", "-qm", "draft")
    return proj


def edit(old, new):
    text = VOCAB.read_text()
    assert old in text
    VOCAB.write_text(text.replace(old, new, 1))


# ---- counting ------------------------------------------------------------- #
def test_counting_the_draft_gives_the_same_tables_as_build(proj, capsys):  # noqa: F811
    js(capsys, "run", "--yes")
    cli(capsys, "approve", "plan", "breakfast", "--confirm", _hash8(capsys, "plan"))
    assert cli(capsys, "build")[0] == 0
    built = pd.read_csv("out/breakfast/kw_tables.csv")
    cfg = yaml.safe_load(Path("flashtopic.yaml").read_text())
    cfg["defaults"]["vocab"] = "vocab/{run}.yaml"
    Path("flashtopic.yaml").write_text(yaml.safe_dump(cfg))
    assert cli(capsys, "draft", "--from-build")[0] == 0
    rc, d, _ = js(capsys, "count")
    assert rc == 0 and d["runs"][0]["status"] == "counted"
    pd.testing.assert_frame_equal(pd.read_csv("out/breakfast/kw_tables.csv"), built)
    assert cli(capsys, "draft", "--from-build")[0] == 2  # never over an existing file


def test_count_needs_neither_the_plan_nor_the_sweep(drafted, capsys):
    for f in ("plan.yaml", "entities_raw.jsonl", "keyword_candidates.csv"):
        Path("out/breakfast", f).unlink()
    rc, d, _ = js(capsys, "count")
    assert rc == 0 and d["runs"][0]["status"] == "counted"
    assert js(capsys, "count")[1]["runs"][0]["status"] == "up_to_date"
    info = json.loads(Path("out/breakfast/tables.json").read_text())
    assert info["release"] is None and info["content_hash"] == content_hash(load_vocabulary(VOCAB))


def test_draft_never_overwrites_edits(drafted, capsys):
    v = yaml.safe_load(VOCAB.read_text())
    table = next(iter(v["tables"]))
    gone = next(iter(v["tables"][table]["labels"]))
    del v["tables"][table]["labels"][gone]
    VOCAB.write_text("# mine\n" + yaml.safe_dump(v, sort_keys=False))
    before = VOCAB.read_text()
    rc, d, _ = js(capsys, "draft")
    r = d["runs"][0]
    assert rc == 0 and r["status"] == "kept" and [x["label"] for x in r["not_in_yours"]] == [f"{table}: {gone}"]
    assert VOCAB.read_text() == before


def test_commands_of_the_other_workflow_point_to_the_right_one(drafted, capsys):
    rc, _, err = js(capsys, "build")
    assert rc == 2 and json.loads(err)["error"]["hint"] == "flashtopic vocab count breakfast"
    assert "release" in cli(capsys, "approve", "tables", "breakfast", "--confirm", "x")[2]
    rc, _, err = js(capsys, "check")
    assert rc == 1 and json.loads(err)["error"]["hint"] == "flashtopic vocab count breakfast"


def test_a_broken_vocabulary_is_a_config_error_naming_the_label(drafted, capsys):
    VOCAB.write_text("tables:\n  Foods:\n    labels:\n      Oatmeal: 'oat('\n")
    for verb in ("status", "count"):
        rc, _, err = js(capsys, verb)
        assert rc == 78 and "Foods: Oatmeal" in json.loads(err)["error"]["message"]


# ---- releasing ------------------------------------------------------------ #
def test_release_edit_release_and_rebuild_the_old_tables(drafted, capsys):
    rc, d, _ = js(capsys, "run", "--yes")
    assert rc == 3 and d["runs"][0]["stopped_at"] == "release"
    v1_tables = Path("out/breakfast/kw_tables.csv").read_bytes()
    assert cli(capsys, "site")[0] == 3
    assert js(capsys, "release", "breakfast", "--confirm", "deadbeef")[0] == 2
    rc, d, _ = _release(capsys)
    assert rc == 0 and d["version"] == 1 and Path(d["path"]) == Path("releases/breakfast/v1.yaml").resolve()
    assert json.loads(Path("out/breakfast/tables.json").read_text())["release"] == 1
    assert js(capsys, "status")[1]["runs"][0]["next"] is None and cli(capsys, "site")[0] == 0
    assert _release(capsys)[1]["status"] == "up_to_date"  # nothing changed

    edit("Greek yogurt:", "Yogurt, any:")
    assert _rel(capsys)["status"] == "changed" and cli(capsys, "site")[0] == 3
    rc, _, err = _release(capsys)
    assert rc == 1 and json.loads(err)["error"]["hint"] == "flashtopic vocab count breakfast"  # not counted yet
    js(capsys, "count")
    rc, _, err = _release(capsys)
    assert rc == 1 and "uncommitted changes" in err
    git("commit", "-qam", "rename")
    rc, d, _ = _release(capsys, "--changes", "Renamed a label.")
    assert rc == 0 and d["version"] == 2
    h = load_release("releases/breakfast/v2.yaml").header
    assert h["supersedes"] == 1 and h["changes"] == "Renamed a label." and h["source"]["vocab"] == "vocab/breakfast.yaml"
    assert h["source"]["commit"] == subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    rc, d, _ = js(capsys, "count", "--release", "1")
    assert rc == 0 and Path("out/breakfast/releases/v1/kw_tables.csv").read_bytes() == v1_tables
    assert json.loads(Path("out/breakfast/releases/v1/tables.json").read_text())["release"] == 1
    assert _rel(capsys)["status"] == "released"  # counting an old one leaves the current state alone
    assert cli(capsys, "count", "--release", "9")[0] == 2


def test_release_refuses_failed_examples_and_untracked_files(drafted, capsys):
    v = yaml.safe_load(VOCAB.read_text())
    t = next(iter(v["tables"].values()))["labels"]
    name = next(iter(t))
    t[name] = {"regex": "oat", "must_match": ["toast"]}
    VOCAB.write_text(yaml.safe_dump(v, sort_keys=False))
    git("commit", "-qam", "bad example")
    js(capsys, "count")
    rc, _, err = _release(capsys)
    assert rc == 4 and "must_match 1" in err and not Path("releases").exists()
    del t[name]["must_match"]
    VOCAB.write_text(yaml.safe_dump(v, sort_keys=False))
    js(capsys, "count")
    git("rm", "-q", "--cached", str(VOCAB))
    git("commit", "-qm", "untrack")
    rc, _, err = _release(capsys)
    assert rc == 1 and "not tracked" in err


def test_releases_lists_them_and_catches_an_edit(drafted, capsys):
    js(capsys, "count")
    assert _release(capsys)[0] == 0
    rc, d, _ = js(capsys, "releases")
    assert rc == 0 and [(r["version"], r["ok"]) for r in d["runs"][0]["releases"]] == [(1, True)]
    p = Path("releases/breakfast/v1.yaml")
    p.write_text(p.read_text().replace("yogurt", "yoghurt"))
    rc, d, _ = js(capsys, "releases")
    assert rc == 4 and "edited after it was released" in d["runs"][0]["releases"][0]["problem"]
    assert cli(capsys, "count", "--release", "1")[0] == 4


def test_write_release_by_itself(tmp_path):
    v = Vocabulary.from_tables({"Foods": {"Crêpes": r"\bcr[eê]pes?\b", "Oats": "oats"}})
    v["Foods: Oats"].cue, v["Foods: Oats"].note = "eat", "yes"
    kw = dict(id="q", title="Q?", prompts=["Q?"], source=SOURCE)
    r = write_release(v, tmp_path, **kw)
    back = load_release(r.path)
    assert back.version == 1 and content_hash(back.vocab) == content_hash(v) == r.content_hash
    assert yaml.safe_load(r.path.read_text())["tables"]["Foods"]["labels"]["Crêpes"] == {
        "regex": r"\bcr[eê]pes?\b", "scope": "text", "findable": "yes"}
    with pytest.raises(ReleaseError, match="nothing changed since v1"):
        write_release(v, tmp_path, **kw)
    v["Foods: Oats"].regex = "oats?"
    assert write_release(v, tmp_path, **kw).header["supersedes"] == 1
    with pytest.raises(ReleaseError, match="holds releases of 'q'"):
        write_release(Vocabulary.from_tables({"A": {"b": "c"}}), tmp_path, **{**kw, "id": "other"})
    (tmp_path / "v1.yaml").unlink()
    with pytest.raises(ReleaseError, match="restore the missing"):
        write_release(Vocabulary.from_tables({"A": {"b": "c"}}), tmp_path, **kw)
    with pytest.raises(ReleaseError, match="a-z"):
        write_release(v, tmp_path / "x", **{**kw, "id": "Q 1"})
    (tmp_path / "v10.yaml").write_text("")
    assert [p.name for p in list_releases(tmp_path)] == ["v2.yaml", "v10.yaml"]


def test_hashes_cover_what_changes_the_tables():
    a = Vocabulary.from_dict({"tables": {"T": {"labels": {"x": "a", "y": "b"}}}})
    b = Vocabulary.from_dict({"tables": {"T": {"labels": {"x": {"regex": "a", "findable": True}, "y": "b"}}}})  # `findable: yes`
    c = Vocabulary.from_dict({"tables": {"T": {"labels": {"y": "b", "x": "a"}}}})
    assert content_hash(a) == content_hash(b) != content_hash(c)  # written another way; other row order
    t, g = {1: "oats", 2: "eggs"}, {1: "A", 2: "B"}
    assert answers_hash(t, g) == answers_hash({2: "eggs", 1: "oats"}, g) != answers_hash(t, {1: "B", 2: "B"})


def test_git_source_outside_a_repository(tmp_path):
    (tmp_path / "v.yaml").write_text("x")
    with pytest.raises(ReleaseError, match="not in a git repository"):
        git_source(tmp_path / "v.yaml")


def test_count_vocabulary_for_several_prompts(tmp_path):
    v = Vocabulary.from_tables({"Foods": {"Oats": "oats"}})
    sh, _ = count_vocabulary({"a": {1: "oats", 2: "eggs"}, "b": {1: "oats"}}, {"a": {1: "M", 2: "N"}, "b": {1: "M"}}, v,
                             tmp_path, log=lambda *_: None)
    s = sh.set_index(["by", "group"]).share.to_dict()
    assert s[("model", "M")] == 1 and s[("model", "N")] == 0 and s[("prompt", "a")] == 0.5 and s[("prompt", "b")] == 1


# ---- merging, renaming, concepts ------------------------------------------ #
FILE = """\
# top
tables:
  Foods:
    labels:
      # about oats
      Oatmeal: '\\boatmeal\\b'
      Eggs: eggs?   # keep me
      # about porridge
      Porridge:
        regex: \\bporridge\\b
        must_match:
        - warm porridge
      Grits: grits
  Drinks:
    labels:
      Coffee: coffee
"""


def test_merge_keeps_the_rest_of_the_file(tmp_path):
    p = tmp_path / "v.yaml"
    p.write_text(FILE)
    merge_in_file(p, "Foods", ["Oatmeal", "Porridge", "Grits"], "Hot cereal")
    text = p.read_text()
    for c in ("# top", "# about oats", "Eggs: eggs?   # keep me", "# about porridge", "      Coffee: coffee"):
        assert c in text
    v = load_vocabulary(p)
    lab = v["Foods: Hot cereal"]
    assert list(v.tables["Foods"].labels) == ["Hot cereal", "Eggs"]
    assert lab.was == ["Oatmeal", "Porridge", "Grits"] and lab.must_match == ["warm porridge"]
    assert all(lab.search(x) for x in ("oatmeal", "porridge", "grits"))
    merge_in_file(p, "Foods", ["Hot cereal"], "Cereal")  # one label: a rename
    assert load_vocabulary(p)["Foods: Cereal"].was == ["Hot cereal", "Oatmeal", "Porridge", "Grits"]


@pytest.mark.parametrize("text, labels, name, why", [
    (FILE, ["Oatmeal"], None, "two or more"), (FILE, ["Oatmeal", "Toast"], None, "no label 'Toast'"),
    (FILE, ["Oatmeal", "Grits"], "Eggs", "already has"),
    (FILE.replace("Grits: grits", "Grits: {regex: grits, cue: eat}"), ["Oatmeal", "Grits"], None, "different scope or cue"),
    (FILE.replace("Grits: grits", "Grits: {concept: Corn}"), ["Oatmeal", "Grits"], None, "shared concept"),
    ("tables: {Foods: {labels: {Oatmeal: oats, Grits: grits}}}\n", ["Oatmeal", "Grits"], None, "can't edit safely"),
])
def test_merge_refuses_and_leaves_the_file_alone(tmp_path, text, labels, name, why):
    p = tmp_path / "v.yaml"
    p.write_text(text)
    with pytest.raises(ValueError, match=why):
        merge_in_file(p, "Foods", labels, name)
    assert p.read_text() == text


def test_merge_command_and_diff_against_a_release(drafted, capsys):
    js(capsys, "count")
    _release(capsys)
    v = load_vocabulary(VOCAB)
    table = next(t for t in v.tables.values() if len(t.labels) > 2)
    a, b, c = list(table.labels)[:3]
    before = VOCAB.read_text()
    rc, d, _ = js(capsys, "merge", "breakfast", f"{table.name}: {a}", b, "--dry-run")
    assert rc == 0 and d["was"] == [b] and VOCAB.read_text() == before
    assert js(capsys, "merge", "breakfast", f"{table.name}: {a}", b)[0] == 0
    assert js(capsys, "merge", "breakfast", f"{table.name}: {c}", "--name", "Renamed")[0] == 0
    rc, d, _ = js(capsys, "diff", "breakfast", "--release", "1")
    assert rc == 0 and d["labels"]["added"] == d["labels"]["removed"] == []
    assert {r["label"]: r["was"] for r in d["labels"]["renamed"]} == {
        f"{table.name}: {a}": [f"{table.name}: {b}"], f"{table.name}: Renamed": [f"{table.name}: {c}"]}
    assert "Renamed" not in {s["label"] for s in d["shares"]}  # a rename alone moves no share
    assert cli(capsys, "merge", "breakfast", f"{table.name}: {a}", "Nonesuch")[0] == 2
    # merged under a new name: the share before is the first label's, not 0
    js(capsys, "merge", "breakfast", f"{table.name}: {a}", "Renamed", "--name", "Both")
    k = pd.read_csv("out/breakfast/kw_tables.csv")
    was = k[(k.table == table.name) & (k.label == a) & (k.group == "All")].share.item()
    both = [s for s in js(capsys, "diff", "breakfast", "--release", "1")[1]["shares"] if s["label"] == "Both"]
    assert was > 0 and [s["before"] for s in both if s["group"] == "All"] == [was]


def test_shared_concepts_are_linked_in_the_file_and_written_out_in_the_release(drafted, capsys):
    Path("concepts.yaml").write_text("concepts:\n  Yogurt:\n    regex: yog?h?urt\n    must_match: [yoghurt]\n")
    cfg = yaml.safe_load(Path("flashtopic.yaml").read_text())
    cfg["defaults"]["concepts"] = "concepts.yaml"
    Path("flashtopic.yaml").write_text(yaml.safe_dump(cfg))
    VOCAB.write_text("tables:\n  Foods:\n    labels:\n      Yogurt, any: {concept: Yogurt}\n")
    git("add", "concepts.yaml")
    git("commit", "-qam", "concept")
    assert js(capsys, "count")[0] == 0 and _release(capsys)[0] == 0
    r = load_release("releases/breakfast/v1.yaml")
    lab = r.vocab["Foods: Yogurt, any"]
    assert lab.regex == "yog?h?urt" and lab.must_match == ["yoghurt"] and r.header["source"]["uses"] == ["concepts.yaml"]
    Path("concepts.yaml").write_text("concepts:\n  Yogurt: yogh?urt\n")
    assert _rel(capsys)["status"] == "changed"  # editing the concept changes every vocabulary using it
    VOCAB.write_text("tables: {Foods: {labels: {Y: {concept: Skyr}}}}\n")
    assert "doesn't define" in js(capsys, "count")[2]


def test_draft_links_concept_labels(proj, capsys):  # noqa: F811
    Path("concepts.yaml").write_text("concepts:\n  Dairy:\n    regex: yogh?urt\n    aliases: [Greek yogurt]\n    must_match: [yoghurt]\n")
    cfg = yaml.safe_load(Path("flashtopic.yaml").read_text())
    cfg["defaults"] |= {"vocab": "vocab/{run}.yaml", "concepts": "concepts.yaml"}
    Path("flashtopic.yaml").write_text(yaml.safe_dump(cfg))
    js(capsys, "run", "--yes")
    cli(capsys, "approve", "plan", "breakfast", "--confirm", _hash8(capsys, "plan"))
    js(capsys, "draft")
    labels = {k: v for t in yaml.safe_load(VOCAB.read_text())["tables"].values() for k, v in t["labels"].items()}
    assert labels["Greek yogurt"] == {"concept": "Dairy"}
    assert js(capsys, "count")[0] == 0


# ---- settings ------------------------------------------------------------- #
def test_table_sets_is_another_name_for_runs_and_files_are_not_shared(tmp_path):
    from flashtopic.vocab.project import ConfigError, load_project

    (tmp_path / "d.jsonl").write_text("{}\n")
    sets = {n: {"data": "d.jsonl", "out": f"out/{n}"} for n in ("a", "b")}

    def load(cfg):
        (tmp_path / "flashtopic.yaml").write_text(yaml.safe_dump(cfg))
        return load_project(cwd=tmp_path, env={})

    p = load({"defaults": {"vocab": "vocab/{run}.yaml"}, "table_sets": sets, "site": {"table_sets": ["a"]}})
    assert p.runs["b"].vocab_file == tmp_path.resolve() / "vocab/b.yaml" and p.raw["site"]["runs"] == ["a"]
    assert p.runs["b"].release_dir == tmp_path.resolve() / "releases/b"
    with pytest.raises(ConfigError, match="same file"):
        load({"defaults": {"vocab": "vocab.yaml"}, "table_sets": sets})
    with pytest.raises(ConfigError, match="not both"):
        load({"runs": sets, "table_sets": sets})


def test_count_release_refuses_other_answers_unless_forced(drafted, capsys):
    js(capsys, "count")
    assert _release(capsys)[0] == 0
    assert js(capsys, "count", "--release", "1")[1]["runs"][0]["same_answers"] is True
    rebuilt = Path("out/breakfast/releases/v1/kw_tables.csv").read_bytes()
    cfg = yaml.safe_load(Path("flashtopic.yaml").read_text())
    cfg["defaults"]["tables"]["per_group"] = 2  # fewer answers per model than v1 was released with
    Path("flashtopic.yaml").write_text(yaml.safe_dump(cfg))
    rc, _, err = js(capsys, "count", "--release", "1")
    e = json.loads(err)["error"]
    assert rc == 1 and e["code"] == "ANSWERS_CHANGED" and e["hint"].endswith("--release 1 --force")
    assert Path("out/breakfast/releases/v1/kw_tables.csv").read_bytes() == rebuilt  # untouched
    rc, d, _ = js(capsys, "count", "--release", "1", "--dry-run")
    assert rc == 0 and d["runs"][0]["same_answers"] is False
    rc, d, err = js(capsys, "count", "--release", "1", "--force")
    assert rc == 0 and d["runs"][0]["same_answers"] is False and "--force" in err


def test_the_stance_tables_from_the_plan_are_an_input_of_count(drafted, capsys):
    js(capsys, "count")
    assert js(capsys, "count")[1]["runs"][0]["status"] == "up_to_date"
    plan = Path("out/breakfast/plan.yaml")
    p = yaml.safe_load(plan.read_text())
    axis = next(a for a in p["axes"] if a.get("kind") != "claims")
    axis["kind"] = "claims"  # its labels now get the missing-cue lint
    plan.write_text(yaml.safe_dump(p, sort_keys=False))
    assert js(capsys, "status")[1]["runs"][0]["stages"]["count"]["status"] != "done"
    assert js(capsys, "count")[1]["runs"][0]["status"] == "counted"


def test_an_edited_release_stops_release_site_and_run_but_not_status(drafted, capsys):
    js(capsys, "count")
    assert _release(capsys)[0] == 0
    p = Path("releases/breakfast/v1.yaml")
    p.write_text(p.read_text().replace("yogurt", "yoghurt"))
    rc, d, _ = js(capsys, "status", "breakfast")
    st = d["runs"][0]
    assert rc == 0 and st["release"]["status"] == "broken" and "edited after" in st["release"]["problem"]
    assert st["next"] == "flashtopic vocab releases breakfast"
    assert "not as released" in cli(capsys, "status", "breakfast")[1]
    for argv in (("release", "breakfast", "--confirm", st["release"]["hash8"]), ("site",), ("run", "--yes")):
        rc, _, err = js(capsys, *argv)
        assert rc == 4 and json.loads(err)["error"]["hint"] == "flashtopic vocab releases breakfast", argv


# ---- the smaller fixes ---------------------------------------------------- #
def test_merge_moves_the_comments_of_merged_labels_above_the_merged_label(tmp_path):
    p = tmp_path / "v.yaml"
    p.write_text(FILE.replace("        must_match:\n", "        # warm porridge is still porridge\n        must_match:\n"))
    merge_in_file(p, "Foods", ["Oatmeal", "Porridge"])
    lines = p.read_text().splitlines()
    i = lines.index("      Oatmeal:")
    assert lines[i - 3:i] == ["      # about oats", "      # about porridge", "      # warm porridge is still porridge"]
    assert lines[lines.index("      Grits: grits") - 1] == "      Eggs: eggs?   # keep me"  # nothing left over
    assert load_vocabulary(p)["Foods: Oatmeal"].was == ["Porridge"]


@pytest.mark.parametrize("text", [
    "base: &b {regex: oats}\ntables:\n  Foods:\n    labels:\n      Oatmeal: *b\n      Grits: grits\n",
    "tables:\n  Foods:\n    labels:\n      Oatmeal: &o {regex: oats}\n      Grits:\n        <<: *o\n        note: x\n",
])
def test_merge_refuses_yaml_aliases(tmp_path, text):
    p = tmp_path / "v.yaml"
    p.write_text(text)
    with pytest.raises(ValueError, match="anchors, aliases or merge keys"):
        merge_in_file(p, "Foods", ["Oatmeal", "Grits"])
    assert p.read_text() == text


def test_git_source_reports_a_git_failure_as_one(tmp_path, monkeypatch):
    from flashtopic.vocab import release

    f = tmp_path / "v.yaml"
    f.write_text("tables: {}\n")
    git("init", "-q", str(tmp_path))
    git("-C", str(tmp_path), "add", "v.yaml")
    git("-C", str(tmp_path), "commit", "-qm", "v")
    run = subprocess.run

    def failing_status(argv, **kw):
        if "status" in argv:
            return subprocess.CompletedProcess(argv, 128, "", "fatal: detected dubious ownership in repository")
        return run(argv, **kw)

    monkeypatch.setattr(release.subprocess, "run", failing_status)
    with pytest.raises(ReleaseError, match="git status failed.*dubious ownership"):
        git_source(f)


def test_site_may_not_use_both_names_either(tmp_path):
    from flashtopic.vocab.project import ConfigError, load_project

    (tmp_path / "d.jsonl").write_text("{}\n")
    cfg = {"runs": {"a": {"data": "d.jsonl", "out": "out/a"}}, "site": {"runs": ["a"], "table_sets": ["a"]}}
    (tmp_path / "flashtopic.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ConfigError, match="'site.runs' or 'site.table_sets'"):
        load_project(cwd=tmp_path, env={})


@pytest.mark.parametrize("label, want", [
    ({"regex": "oats", "findable": True}, "yes"), ({"regex": "oats", "findable": "partial"}, "partial"),
    ({"regex": "oats", "findable": False}, "findable is yes .* or partial, not False"),
    ({"regex": "oats", "findable": "maybe"}, "not 'maybe'"),
    (1945, "read as a number; put it in quotes"), ({"regex": 1945}, "read as a number"),
])
def test_label_values_yaml_reads_differently(label, want):
    d = {"tables": {"Years": {"labels": {"War": label}}}}
    if want in ("yes", "partial"):
        assert Vocabulary.from_dict(d)["Years: War"].findable == want
    else:
        with pytest.raises(ValueError, match=want):
            Vocabulary.from_dict(d)


def test_snapshots_keep_tables_json_and_diff_says_when_the_answers_changed(drafted, capsys):
    js(capsys, "count")
    cfg = yaml.safe_load(Path("flashtopic.yaml").read_text())
    cfg["defaults"]["tables"]["per_group"] = 2
    Path("flashtopic.yaml").write_text(yaml.safe_dump(cfg))
    js(capsys, "count")
    snap = Path("out/breakfast/.history/1")
    assert (snap / "tables.json").exists() and (snap / "precision_sample.csv").exists()
    rc, d, _ = js(capsys, "diff", "breakfast")
    assert rc == 0 and d["answers_changed"] is True
    assert "the answers changed too" in cli(capsys, "diff", "breakfast")[1]
    js(capsys, "count", "--force")  # same answers as the last count
    assert js(capsys, "diff", "breakfast")[1]["answers_changed"] is False


def test_review_findable_values_are_ones_the_loader_reads(tmp_path):
    from flashtopic.vocab.review import parse_review
    from flashtopic.vocab.vocabulary import save_vocabulary

    v, changes, _ = parse_review("tables:\n  Foods:\n    labels:\n"
                                 "      Oatmeal: {regex: oats, findable: yes}\n"
                                 "      Grits: {regex: grits, findable: partial}\n"
                                 "      Toast: {regex: toast, findable: maybe}\n")
    assert [lab.findable for lab in v.labels()] == ["yes", "partial", "partial"]
    assert any("Toast" in c and "'maybe'" in c and "kept as partial" in c for c in changes)
    save_vocabulary(v, tmp_path / "v.yaml")
    assert len(load_vocabulary(tmp_path / "v.yaml").labels()) == 3
    old = {"tables": {"Foods": {"labels": {"Oatmeal": {"regex": "oats", "findable": "True"}}}}}  # as saved before
    assert Vocabulary.from_dict(old)["Foods: Oatmeal"].findable == "yes"
