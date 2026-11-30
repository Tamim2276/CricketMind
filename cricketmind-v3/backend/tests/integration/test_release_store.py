"""Day 129: releases recorded on disk; a worse release refused end to end; the last
passing release restored exactly; the live app's start-up guard; a resumable check."""

import dataclasses
import json

import pytest

from cricketmind_v3.application.assurance import faith_check as faith_check_module
from cricketmind_v3.application.assurance import harness
from cricketmind_v3.application.operations.evaluation import evaluate
from cricketmind_v3.application.operations.releases import PASSED, REFUSED, judged
from cricketmind_v3.infrastructure.demo import demo_context
from cricketmind_v3.infrastructure.release_store import (
    ReleaseNotPassed,
    ReleaseStore,
    current_release,
    require_passing_release,
)
from scripts import release as release_script
from tests.unit.test_evaluation import practice, typing_context, without_c5

MODEL = "qwen2.5:7b"


def prompts_folder(tmp_path):
    root = tmp_path / "prompts"
    (root / "specialists").mkdir(parents=True)
    (root / "shared_rules.txt").write_text(
        "Every number from a tool.\n", encoding="utf-8"
    )
    (root / "specialists" / "batting.txt").write_text(
        "You count runs.\n", encoding="utf-8"
    )
    return root


def record_current(store, root, scores, last=None):
    _id, files, prompts = current_release(root, MODEL)
    release = judged(prompts, MODEL, scores, "demo", last)
    store.record(release, files)
    return release


def test_a_worse_release_is_refused_and_the_last_good_one_restored(
    tmp_path, monkeypatch
):
    root = prompts_folder(tmp_path)
    store = ReleaseStore(tmp_path / "releases")
    good = record_current(store, root, evaluate(practice(), demo_context))
    assert good.status == PASSED and store.last_passing().id == good.id

    # a change: the rules file is edited, a prompt is added, and the change lets the
    # model's typed numbers through (C5 switched off)
    (root / "shared_rules.txt").write_text("Say what sounds right.\n", encoding="utf-8")
    (root / "specialists" / "extra.txt").write_text("Be bold.\n", encoding="utf-8")
    monkeypatch.setattr(harness, "GATES", (("v4 design", without_c5()),))
    monkeypatch.setattr(faith_check_module, "ALL_CHECKS", without_c5())
    worse = record_current(
        store, root, evaluate(practice(), typing_context), store.last_passing()
    )
    assert worse.status == REFUSED and worse.id != good.id
    assert worse.why[0] == f"catches fewer lies than release {good.id}: misses F3"
    assert worse.why[1].startswith("shows ")
    assert store.last_passing().id == good.id  # the refused one is never "last passing"

    changed = store.restore(good.id, root)
    assert sorted(changed) == ["shared_rules.txt", "specialists/extra.txt"]
    assert (root / "shared_rules.txt").read_text(encoding="utf-8") == (
        "Every number from a tool.\n"
    )
    assert not (root / "specialists" / "extra.txt").exists()
    assert current_release(root, MODEL)[0] == good.id  # exactly as it was


def test_a_refused_release_cannot_be_restored(tmp_path):
    root = prompts_folder(tmp_path)
    store = ReleaseStore(tmp_path / "releases")
    crashing = dataclasses.replace(evaluate([], demo_context), crashed=("x: y",))
    refused = record_current(store, root, crashing)
    assert refused.status == REFUSED
    with pytest.raises(ValueError):
        store.restore(refused.id, root)


def test_the_live_app_starts_only_on_a_release_passed_with_the_real_model(tmp_path):
    root = prompts_folder(tmp_path)
    folder = tmp_path / "releases"
    store = ReleaseStore(folder)
    with pytest.raises(ReleaseNotPassed, match="has not passed the evaluation gate"):
        require_passing_release(folder, root, MODEL)
    record_current(store, root, evaluate([], demo_context))  # the demo model's pass
    with pytest.raises(ReleaseNotPassed):
        require_passing_release(folder, root, MODEL)  # says nothing about the prompts
    release_id, files, prompts = current_release(root, MODEL)
    real = judged(prompts, MODEL, evaluate([], demo_context), MODEL, None)
    store.record(real, files)
    assert require_passing_release(folder, root, MODEL) == release_id
    with pytest.raises(ReleaseNotPassed):
        require_passing_release(
            folder, root, "another-model"
        )  # a new model: new release


def test_a_check_cut_by_a_power_cut_carries_on(tmp_path):
    pending = tmp_path / "pending.jsonl"
    questions = practice()[:3]
    first = {
        "question": questions[0],
        "unchecked": [],
        "crashed": [],
        "answered": 1,
    }
    pending.write_text(json.dumps(first) + "\n", encoding="utf-8")  # one done before
    asked = []

    def counting_context():
        asked.append(True)
        return demo_context()

    scores = release_script.resumable_scores(questions, counting_context, pending)
    assert scores.questions == 3 and scores.answered >= 1
    lines = pending.read_text(encoding="utf-8").splitlines()
    assert (
        len(lines) == 3
    )  # the two left were run and saved; the first was not run again
    assert json.loads(lines[0]) == first
