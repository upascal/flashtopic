"""Codebook set releases: numbered, frozen, confirmed by hash, checked on load, diffed."""

from __future__ import annotations

import asyncio
import json
import subprocess
from types import SimpleNamespace

import pytest

import flashtopic.prevalence.judge as judge
from flashtopic.prevalence.codebook import (
    Codebook, Component, check_frozen, codebook_hash, to_markdown,
)
from flashtopic.prevalence.codebook_release import (
    CodebookReleaseError, diff_releases, git_source, hash8, latest_release, list_releases,
    load_release, read_codebook_folder, release_status, set_content_hash, write_release,
)

RULES = "The unit is one whole response.\nA passing mention counts."
SRC = {"repo": "synthetic", "commit": "0" * 40, "files": ["codebooks/"]}


def codebooks():
    return [
        Codebook("widgets", "Widgets", "The response names a widget.", ["A widget was built."],
                 notes="Drafted for a test."),
        Codebook("widget_cause", "Widget cause", "A widget causes a gadget.", ["Widgets make gadgets."],
                 components=[Component("W", "names a widget"), Component("G", "names a gadget")],
                 formula="W & G"),
    ]


def release(cbs, rules, folder, **kw):
    st = release_status(cbs, rules, folder)
    return write_release(cbs, rules, folder, id="widgets_set", title="Widget facts", source=SRC,
                         confirm=st["hash8"], **kw)


def test_release_round_trip_and_numbering(tmp_path):
    cbs = codebooks()
    st = release_status(cbs, RULES, tmp_path)
    assert st["status"] == "unreleased" and st["version"] is None and len(st["hash8"]) == 8

    r1 = release(cbs, RULES, tmp_path)
    assert r1.version == 1 and r1.label == "widgets_set@v1" and r1.path.name == "v1.json"
    assert release_status(cbs, RULES, tmp_path)["status"] == "released"
    back = load_release(r1.path)
    assert [c.to_dict() | {"frozen": None} for c in back.codebooks] == \
        [c.to_dict() | {"frozen": None} for c in cbs]
    assert back.rules == RULES and back.content_hash == set_content_hash(cbs, RULES)
    assert back.header["codebook_hashes"]["widgets"] == codebook_hash(cbs[0], RULES)

    with pytest.raises(CodebookReleaseError, match="nothing changed"):
        release(cbs, RULES, tmp_path)

    cbs[0].definition = "The response names a widget or a sprocket."
    assert release_status(cbs, RULES, tmp_path)["status"] == "changed"
    r2 = release(cbs, RULES, tmp_path, changes="Sprockets count.")
    assert r2.version == 2 and r2.header["supersedes"] == 1 and r2.header["changes"] == "Sprockets count."
    assert [p.name for p in list_releases(tmp_path)] == ["v1.json", "v2.json"]
    assert latest_release(tmp_path).version == 2

    r3 = release(cbs, RULES + "\nHedged statements count.", tmp_path)  # rules alone are a change
    assert r3.version == 3


def test_confirm_is_the_gate(tmp_path):
    cbs = codebooks()
    with pytest.raises(CodebookReleaseError, match="does not match"):
        write_release(cbs, RULES, tmp_path, id="widgets_set", title="t", source=SRC, confirm="deadbeef")
    stale = release_status(cbs, RULES, tmp_path)["hash8"]
    cbs[1].definition = "Changed after the person looked."
    with pytest.raises(CodebookReleaseError, match="does not match"):
        write_release(cbs, RULES, tmp_path, id="widgets_set", title="t", source=SRC, confirm=stale)
    assert list_releases(tmp_path) == []


def test_refuses_edits_gaps_and_other_sets(tmp_path):
    r1 = release(codebooks(), RULES, tmp_path)
    d = json.loads(r1.path.read_text())
    d["rules"] += "\nSneaky."
    edited = tmp_path / "edited"
    edited.mkdir()
    (edited / "v1.json").write_text(json.dumps(d))
    with pytest.raises(CodebookReleaseError, match="edited after it was released"):
        load_release(edited / "v1.json")

    (tmp_path / "v3.json").write_text(r1.path.read_text())
    with pytest.raises(CodebookReleaseError):  # v3 says it is v1, and v2 is missing
        release_status(codebooks(), RULES, tmp_path)
    (tmp_path / "v3.json").unlink()

    cbs = codebooks()
    cbs[0].label = "Changed"
    st = release_status(cbs, RULES, tmp_path)
    with pytest.raises(CodebookReleaseError, match="holds releases of"):
        write_release(cbs, RULES, tmp_path, id="other_set", title="t", source=SRC, confirm=st["hash8"])
    with pytest.raises(CodebookReleaseError, match="duplicate"):
        release_status(codebooks() + codebooks()[:1], RULES, tmp_path)


def test_loaded_codebooks_are_frozen_under_the_release_rules(tmp_path, monkeypatch):
    r = load_release(release(codebooks(), RULES, tmp_path).path)
    for c in r.codebooks:
        check_frozen(c, r.rules)
        with pytest.raises(ValueError):
            check_frozen(c, "other rules")
        with pytest.raises(ValueError):
            check_frozen(c)

    async def fake(system, user, model, response_model, **kw):
        return response_model(discusses=True, confidence=0.9, rationale="r"), \
            SimpleNamespace(error=None, cost_usd=0.0)

    monkeypatch.setattr(judge, "call_llm_structured", fake)
    v = asyncio.run(judge.judge_doc(r.codebook("widgets"), 1, "a widget", "m", cache_dir=tmp_path,
                                    rules=r.rules))
    assert v.codebook_hash == r.header["codebook_hashes"]["widgets"]
    with pytest.raises(ValueError):
        asyncio.run(judge.judge_doc(r.codebook("widgets"), 1, "a widget", "m", cache_dir=tmp_path))


def test_a_new_release_never_reuses_old_verdicts(tmp_path, monkeypatch):
    calls = []

    async def fake(system, user, model, response_model, **kw):
        calls.append(user)
        return response_model(discusses=True, confidence=0.9, rationale="r"), \
            SimpleNamespace(error=None, cost_usd=0.0)

    monkeypatch.setattr(judge, "call_llm_structured", fake)
    rel = tmp_path / "rel"
    cache = tmp_path / "cache"
    cbs = codebooks()
    r1 = load_release(release(cbs, RULES, rel).path)
    asyncio.run(judge.judge_doc(r1.codebook("widgets"), 1, "doc", "m", cache_dir=cache, rules=r1.rules))
    asyncio.run(judge.judge_doc(r1.codebook("widgets"), 1, "doc", "m", cache_dir=cache, rules=r1.rules))
    assert len(calls) == 1
    cbs[0].definition = "The response names a sprocket."  # same topic id, new definition
    r2 = load_release(release(cbs, RULES, rel).path)
    v = asyncio.run(judge.judge_doc(r2.codebook("widgets"), 1, "doc", "m", cache_dir=cache, rules=r2.rules))
    assert len(calls) == 2 and not v.cached and "sprocket" in calls[-1]


def test_diff_shows_what_the_judge_sees(tmp_path):
    cbs = codebooks()
    r1 = release(cbs, RULES, tmp_path)
    assert diff_releases(r1, (cbs, RULES)) == ""
    cbs[0].notes = "Notes change the hash, not the prompt."
    assert diff_releases(r1, (cbs, RULES)) == ""
    cbs[0].definition = "The response names a sprocket."
    cbs.append(Codebook("gadgets", "Gadgets", "Names a gadget.", ["A gadget."]))
    text = diff_releases(r1, (cbs, RULES + "\nHeadings count."))
    assert "added: gadgets" in text and "+Headings count." in text
    assert "-DEFINITION: The response names a widget." in text and "+DEFINITION: The response names a sprocket." in text
    r2 = release(cbs, RULES + "\nHeadings count.", tmp_path)
    assert diff_releases(r2, (codebooks(), RULES)).startswith("removed: gadgets")


def test_read_codebook_folder(tmp_path):
    for c in codebooks():
        (tmp_path / f"{c.topic_id}.md").write_text(to_markdown(c))
    (tmp_path / "rules.md").write_text("\n" + RULES + "\n\n")
    cbs, rules = read_codebook_folder(tmp_path)
    assert [c.topic_id for c in cbs] == ["widget_cause", "widgets"] and rules == RULES
    (tmp_path / "misnamed.md").write_text(to_markdown(codebooks()[0]))
    with pytest.raises(CodebookReleaseError, match="file name"):
        read_codebook_folder(tmp_path)


def test_git_source_needs_committed_files(tmp_path):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    f = tmp_path / "rules.md"
    f.write_text(RULES)
    with pytest.raises(CodebookReleaseError):
        git_source(f)  # no commit yet
    git("add", "rules.md")
    git("commit", "-qm", "rules")
    src = git_source(f)
    assert src["files"] == ["rules.md"] and len(src["commit"]) == 40
    f.write_text(RULES + "\nmore")
    with pytest.raises(CodebookReleaseError, match="uncommitted"):
        git_source(f)


def test_hash8():
    assert hash8("sha256:0123456789abcdef") == "01234567"
