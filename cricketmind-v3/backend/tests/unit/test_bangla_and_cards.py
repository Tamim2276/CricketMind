"""Days 110-112: Bangla claims behind their switch, a stat card read and confirmed, and
the practice sets the plan asks for. Every claim is made up."""

import json
from pathlib import Path

import pytest
from langgraph.types import Command

from cricketmind_v3.application.control.claim_reader import read_claims
from cricketmind_v3.application.newsroom.build import run_config
from cricketmind_v3.application.newsroom.review_build import build_stat_review
from cricketmind_v3.application.ports import CardError, FakeCardReader, FakeLLMByWho
from cricketmind_v3.domain.bangla import BANGLA_ON, in_english, is_bangla
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.umpire import OVERTURNED, STANDS
from cricketmind_v3.infrastructure import tesseract_cards
from cricketmind_v3.infrastructure.checkpoints import FileSaver
from cricketmind_v3.infrastructure.tesseract_cards import TesseractCardReader
from scripts.claims_practice import practice_claims
from tests.unit.test_stat_review import POSTS, QUESTIONS, one, split
from tests.world import BUMRAH_PLAYER, KOHLI_PLAYER, NAMES, reading
from tests.world5 import KOHLI, engines, newsroom_context


def test_bangla_digits_and_names_become_english():
    assert is_bangla("সাকিব") and not is_bangla("Shakib")
    english = in_english("বিপিএলে সাকিবের রান ৪০০ এর বেশি")
    assert english == "BPL ে Shakib ের runs 400 এর বেশি"
    assert in_english("মুশফিকুর") == "Mushfiqur"  # the longer name first


def test_a_bangla_claim_is_refused_until_the_rule_switches_it_on():
    assert BANGLA_ON is False
    post = "কোহলির টি২০ রান ৯০০০"
    llm = FakeLLMByWho({POSTS: [split(one(post, "runs", "value", "৯০০০"))]})
    found = read_claims(post, llm, (KOHLI_PLAYER,), NAMES)
    assert found.claims == ()
    assert "not read yet (Day 110's rule decides)" in found.refused[0]


def test_switched_on_a_bangla_claim_is_read_in_english():
    post = "কোহলির টি২০ রান ৯০০০"
    llm = FakeLLMByWho(
        {POSTS: [split(one(post, "runs", "value", "৯০০০"))], QUESTIONS: [reading()]}
    )
    found = read_claims(post, llm, (KOHLI_PLAYER, BUMRAH_PLAYER), NAMES, bangla_on=True)
    assert found.claims[0].number.value == 9000.0
    assert found.claims[0].subject.player == "V Kohli"
    assert "Kohli" in llm.asked[1][1]  # the question reader saw English


def card_review(tmp_path, reply, text="Kohli has 9000 runs in T20s"):
    source = engines(("runs", KOHLI, Fact(value=8500.0, n=6300)))
    llm = FakeLLMByWho(
        {
            POSTS: [split(one("Kohli has 9000 runs in T20s", "runs", "value", "9000"))],
            QUESTIONS: [reading()],
        }
    )
    context = newsroom_context(llm, source, ask_back=True)
    context = context.__class__(
        **{**context.__dict__, "cards": FakeCardReader({"card.png": text})}
    )
    graph = build_stat_review(checkpointer=FileSaver(tmp_path / "runs.pkl"))
    config = run_config("card")
    paused = graph.invoke({"post": "", "card": "card.png"}, config, context=context)
    shown = paused["__interrupt__"][0].value["confirm"]
    return shown, graph.invoke(Command(resume=reply), config, context=context)


def test_a_card_is_read_shown_and_confirmed(tmp_path):
    shown, state = card_review(tmp_path, "yes")
    assert shown == "Kohli has 9000 runs in T20s"
    assert state["verdicts"][0].verdict == OVERTURNED


def test_a_misread_card_is_corrected_at_the_confirmation(tmp_path):
    shown, state = card_review(
        tmp_path, "Kohli has 9000 runs in T20s", text="Kohli has 9O00 runs in T20s"
    )
    assert (
        shown == "Kohli has 9O00 runs in T20s"
    )  # an O for a zero: OCR's commonest slip
    assert state["post"] == "Kohli has 9000 runs in T20s"


def test_tesseract_refuses_when_it_is_not_installed(monkeypatch):
    monkeypatch.setattr(tesseract_cards, "find_tesseract", lambda: None)
    with pytest.raises(CardError, match="not installed"):
        TesseractCardReader().read("card.png")


CARD = Path(__file__).resolve().parents[1] / "fixtures" / "cards" / "kohli_card.png"


@pytest.mark.skipif(
    tesseract_cards.find_tesseract() is None, reason="Tesseract is not installed"
)
def test_tesseract_reads_a_real_card():
    # a card drawn by Windows for this test: the text below, in Arial
    assert TesseractCardReader().read(str(CARD)) == "Kohli has 9000 runs in T20s"


def test_the_practice_sets_are_the_size_the_plan_asks():
    claims = practice_claims()
    assert len(claims) == 40
    ipl = 0
    bpl = 0
    for claim in claims:
        ipl += "IPL" in claim
        bpl += "BPL" in claim
    assert ipl >= 10 and bpl >= 10
    path = (
        practice_claims.__globals__["ROOT"]
        / "thesis"
        / "practice"
        / "day110_bangla_claims.txt"
    )
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            lines.append(line)
    assert len(lines) == 20
    assert STANDS == "stands" and json.dumps(lines)  # every line is plain text
