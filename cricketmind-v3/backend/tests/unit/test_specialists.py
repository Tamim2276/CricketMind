"""Day 85: the eight specialists. The start-up check passes for all eight, and catches a
broken allow-list or prompt file."""

import dataclasses

import pytest

from cricketmind_v3.domain import specialists
from cricketmind_v3.domain.specialists import (
    ALLOWED_MEASURES,
    SPECIALISTS,
    check_specialists,
)
from cricketmind_v3.infrastructure.prompt_files import (
    PromptFileError,
    read_specialist_voices,
)


def test_the_start_up_check_passes_for_all_eight():
    voices = read_specialist_voices()
    assert len(SPECIALISTS) == 8
    assert sorted(voices) == sorted(SPECIALISTS)
    assert check_specialists(voices) == []


def test_every_measure_on_a_v4_menu_has_one_specialist_at_least():
    from cricketmind_v3.domain.registry import CLAIM_TYPES

    said = set()
    for measures in ALLOWED_MEASURES.values():
        said.update(measures)
    for row in CLAIM_TYPES:
        assert row.name in said, row.name


def test_the_knowledge_agent_has_no_measures():
    assert ALLOWED_MEASURES["knowledge"] == ()


def test_a_broken_allow_list_is_caught(monkeypatch):
    broken = dict(SPECIALISTS)
    broken["batting"] = dataclasses.replace(
        SPECIALISTS["batting"],
        tools=("count", "fly"),
        measures=("strike_rate", "p_dismissal_within_k"),
    )
    monkeypatch.setattr(specialists, "SPECIALISTS", broken)
    problems = check_specialists(read_specialist_voices())
    assert "batting: no tool called fly" in problems
    assert "batting: none of its tools computes p_dismissal_within_k" in problems


def test_a_prompt_file_missing_a_part_is_caught():
    voices = read_specialist_voices()
    voices["venue"] = "How you sound: plain."
    problems = check_specialists(voices)
    assert "venue: its prompt file lacks 'What you find out:', in order" in problems
    del voices["bowling"]
    assert "bowling: no prompt file" in check_specialists(voices)


def test_a_missing_file_stops_the_start(tmp_path):
    with pytest.raises(PromptFileError):
        read_specialist_voices(tmp_path)
