"""Day 132: a brief's items are checked again, and a brief stopped halfway carries on.
The fake world of tests/world5.py: every number made up."""

import dataclasses

from cricketmind_v3.application.operations.briefs import (
    HELD,
    SHOWN,
    brief_item,
    brief_steps,
)
from cricketmind_v3.application.operations.jobs import DONE, MemoryJobLog, run_job
from tests.unit.test_tracing import batting_model
from tests.world5 import KOHLI, RATE, engines, newsroom


def answered_state():
    return newsroom(batting_model(), engines(("strike_rate", KOHLI, RATE)))


def fingerprint_of(state) -> str:
    for receipt in state["receipts"].values():
        return receipt.data
    return ""


def test_an_answer_with_receipts_from_its_snapshot_is_shown():
    state = answered_state()
    item = brief_item("Kohli's strike rate in T20s?", state, fingerprint_of(state))
    assert item.status == SHOWN and item.why == ""
    assert "a strike rate of 135.1 [D, 9841 balls]" in item.text
    assert item.receipts[0]["engine"] == "N8.M1"


def test_an_answer_from_another_snapshot_is_held_out():
    item = brief_item("Kohli?", answered_state(), "another-snapshot")
    assert item.status == HELD and item.why.startswith("receipts from another snapshot")


def test_an_answer_with_a_number_no_receipt_backs_is_held_out():
    state = dict(answered_state())
    report = state["report"]
    # a Writer that slipped a number in
    state["report"] = dataclasses.replace(report, text=report.text + " Not 99.")
    item = brief_item("Kohli?", state, fingerprint_of(state))
    assert item.status == HELD and item.why == "numbers with no receipt: 99"


def test_a_brief_stopped_halfway_carries_on_and_saves_each_answer_once():
    log = MemoryJobLog()
    saved = []
    asked = []
    finished = []

    def ask(question):
        asked.append(question)
        if question == "second?" and len(asked) == 2:
            raise KeyboardInterrupt  # the power goes during the second question
        return answered_state()

    def save_item(number, item):
        saved.append(number)

    def finish():
        finished.append(True)

    state = answered_state()
    steps = brief_steps(
        ["first?", "second?"], ask, fingerprint_of(state), save_item, finish
    )
    try:
        run_job(log, "briefs", "snap1", steps, "me", time_zero)
    except KeyboardInterrupt:
        pass
    assert saved == [1] and finished == []
    steps = brief_steps(
        ["first?", "second?"], ask, fingerprint_of(state), save_item, finish
    )
    again = run_job(log, "briefs", "snap1", steps, "me", time_zero, stale_after=0)
    assert again.status == DONE
    assert asked == ["first?", "second?", "second?"]  # the first was not asked again
    assert saved == [1, 2] and finished == [True]


def time_zero() -> float:
    return 0.0
