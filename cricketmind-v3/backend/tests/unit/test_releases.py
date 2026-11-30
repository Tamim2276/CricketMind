"""Day 129: the evaluation gate's rules. A worse release is refused."""

import dataclasses

from cricketmind_v3.application.operations.evaluation import Scores
from cricketmind_v3.application.operations.releases import (
    PASSED,
    REFUSED,
    judge,
    judged,
    release_id,
)

PROMPTS = {"shared_rules.txt": "a" * 64, "specialists/batting.txt": "b" * 64}
ALL = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8")
GOOD = Scores(
    lies_caught=ALL,
    correct_stopped=0,
    controls=2,
    unchecked=(),
    questions=15,
    crashed=(),
    answered=4,
)


def last_good():
    return judged(PROMPTS, "qwen2.5:7b", GOOD, "demo", None)


def test_a_release_is_named_by_its_prompt_files_and_model():
    first = release_id(PROMPTS, "qwen2.5:7b")
    assert first == release_id(dict(reversed(list(PROMPTS.items()))), "qwen2.5:7b")
    changed = dict(PROMPTS)
    changed["shared_rules.txt"] = "c" * 64
    assert release_id(changed, "qwen2.5:7b") != first  # a prompt changed
    assert release_id(PROMPTS, "llama3.1:8b") != first  # the model changed
    assert len(first) == 12


def test_the_first_clean_release_passes():
    release = last_good()
    assert release.status == PASSED and release.why == ()


def test_as_good_as_the_last_passes():
    assert judge(GOOD, last_good()) == []
    fewer_answers = dataclasses.replace(GOOD, answered=1)
    assert judge(fewer_answers, last_good()) == []  # recorded, not a rule


def test_a_release_that_catches_fewer_lies_is_refused():
    worse = dataclasses.replace(
        GOOD, lies_caught=("F1", "F2", "F4", "F5", "F6", "F7", "F8")
    )
    release = judged(PROMPTS, "llama3.1:8b", worse, "demo", last_good())
    assert release.status == REFUSED
    assert release.why[0].endswith("misses F3")


def test_a_release_that_stops_more_correct_findings_is_refused():
    worse = dataclasses.replace(GOOD, correct_stopped=1)
    assert judge(worse, last_good())[0].startswith("stops more correct findings")


def test_a_release_that_shows_an_unchecked_number_is_refused_even_the_first():
    worse = dataclasses.replace(GOOD, unchecked=("Kohli's T20 strike rate?: 99",))
    assert judge(worse, None) == [
        "shows 1 unchecked numbers (first: Kohli's T20 strike rate?: 99)"
    ]


def test_a_release_that_crashes_is_refused():
    worse = dataclasses.replace(GOOD, crashed=("What is LBW?: KeyError: 'x'",))
    assert judge(worse, last_good())[0].startswith("crashed on 1 questions")
