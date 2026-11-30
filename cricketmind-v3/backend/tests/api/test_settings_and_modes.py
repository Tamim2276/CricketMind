"""Days 115, 116, 125: settings from .env and the environment; the composition root on
the real data (the model is never called); and the server in fake mode, end to end."""

import dataclasses
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cricketmind_v3.api.fake_mode import DemoModel, fake_container
from cricketmind_v3.api.main import create_app
from cricketmind_v3.api.settings import load_settings, read_env_file
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.infrastructure.automation import scheduler_for

DATABASE = Path(__file__).resolve().parents[3] / "data" / "cricket.duckdb"


def test_settings_from_a_file_and_the_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        "# a note\nCRICKETMIND_MODEL='qwen3:8b'\nCRICKETMIND_ORIGINS=http://a.test, http://b.test\n",
        encoding="utf-8",
    )
    assert read_env_file(env)["CRICKETMIND_MODEL"] == "qwen3:8b"
    monkeypatch.delenv("CRICKETMIND_MODEL", raising=False)
    settings = load_settings(env)
    assert settings.model == "qwen3:8b"
    assert settings.origins == ("http://a.test", "http://b.test")
    monkeypatch.setenv("CRICKETMIND_MODEL", "llama3.1:8b")  # the environment wins
    assert load_settings(env).model == "llama3.1:8b"
    assert load_settings(tmp_path / "missing.env").max_clip_bytes == 50 * 1024 * 1024


def test_the_example_settings_file_names_every_setting():
    example = Path(__file__).resolve().parents[2] / ".env.example"
    keys = read_env_file(example)
    for key in (
        "DATABASE",
        "MODEL",
        "RUNS",
        "REPORTS",
        "CLIPS",
        "MAX_CLIP_BYTES",
        "ORIGINS",
        "SCHEDULE",
        "TIMEZONE",
        "REFRESH_AT",
        "JOBS",
        "SNAPSHOTS",
        "PLAYER_META",
        "HAND_LABELS",
        "RELEASES",
        "TRACES",
        "MONITOR",
        "WATCHLIST",
        "BRIEFS",
    ):
        assert f"CRICKETMIND_{key}" in keys


def test_the_scheduler_is_off_unless_switched_on(tmp_path, monkeypatch):
    for key in ("CRICKETMIND_SCHEDULE", "CRICKETMIND_REFRESH_AT"):
        monkeypatch.delenv(key, raising=False)
    missing = tmp_path / "missing.env"
    assert load_settings(missing).schedule is False
    monkeypatch.setenv("CRICKETMIND_SCHEDULE", "on")
    monkeypatch.setenv("CRICKETMIND_REFRESH_AT", "05:30")
    settings = load_settings(missing)
    assert settings.schedule is True and settings.refresh_at == "05:30"


def test_the_scheduler_gets_every_job(tmp_path):
    settings = dataclasses.replace(
        load_settings(tmp_path / "missing.env"),
        jobs=tmp_path / "jobs.db",
        snapshots=tmp_path / "snapshots",
        traces=tmp_path / "traces",
        monitor=tmp_path / "monitor",
        briefs=tmp_path / "briefs",
    )
    scheduler = scheduler_for(settings, fake_container(tmp_path / "fake"))
    names = []
    for job in scheduler.get_jobs():
        names.append(job.id)
    assert sorted(names) == ["monitor", "refresh"]
    assert not scheduler.running  # the app starts it (Day 126)


@pytest.mark.skipif(not DATABASE.exists(), reason="the local database is not here")
def test_the_composition_root_on_the_real_data(tmp_path, monkeypatch):
    from cricketmind_v3.infrastructure.container import live_container

    monkeypatch.setenv("CRICKETMIND_DATABASE", str(DATABASE))
    monkeypatch.setenv("CRICKETMIND_RUNS", str(tmp_path / "runs.db"))
    monkeypatch.setenv("CRICKETMIND_REPORTS", str(tmp_path / "reports.db"))
    container = live_container(load_settings(tmp_path / "none.env"))
    try:
        assert len(container.players) > 10000
        one = container.make_context()
        two = container.make_context()
        assert one.engines is not two.engines  # each run its own cursors (D-082)
        fact = one.engines.fact(
            "strike_rate", CricketSubject(player="V Kohli", match_format="T20I")
        )
        assert fact is not None and fact.receipt is not None
    finally:
        container.close()


def test_the_server_in_fake_mode_answers_end_to_end(tmp_path):
    client = TestClient(create_app(fake_container(tmp_path)))
    body = client.post(
        "/api/queries?wait=true", json={"question": "Kohli's strike rate in T20s?"}
    ).json()
    assert body["status"] == "done"
    assert body["answer"]["body"] == (
        "Batting Analyst: The record shows a strike rate of 135.1 [D, 9841 balls]."
    )
    assert body["answer"]["receipts"][0]["data"] == "fake-mode-made-up-numbers"
    assert body["run"]["plan_by"] == "rules"  # the demo model never plans


def test_the_demo_model_never_writes_a_reading_or_a_plan():
    from cricketmind_v3.application.control.planner import PlanForm
    from cricketmind_v3.application.ports import LLMError

    with pytest.raises(LLMError):
        DemoModel().answer("system", "prompt", PlanForm)
