"""Days 108-109: the verdict in words, and Stat Review end to end with fakes: a post with
three claims (true, false, cherry-picked), an IPL claim and a BPL claim, one about matches
before the data begins, and one true when it was said and not now. Every claim and every
number is made up."""

import json

from cricketmind_v3.application.newsroom.build import run_config
from cricketmind_v3.application.newsroom.review_build import build_stat_review
from cricketmind_v3.application.ports import FakeLLMByWho
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.faith.c4_wording import check_c4
from cricketmind_v3.domain.faith.gate import Context
from cricketmind_v3.domain.findings import Finding
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.domain.umpire import OVERTURNED, STANDS, UMPIRES_CALL
from cricketmind_v3.domain.verdict_words import contradicting
from tests.world import reading
from tests.world5 import KOHLI, engines, newsroom_context

POSTS = "You read cricket posts"
QUESTIONS = "You read cricket questions"


def one(words, metric, kind, number=None, rank=None) -> dict:
    return {
        "words": words,
        "metric": metric,
        "kind": kind,
        "number": number,
        "rank": rank,
        "other_words": None,
    }


def split(*claims, set_aside=()) -> str:
    return json.dumps({"claims": list(claims), "set_aside": list(set_aside)})


def kohli(**changes) -> CricketSubject:
    fields = {"player": "V Kohli", "match_format": "T20"}
    fields.update(changes)
    return CricketSubject(**fields)


def review(post, posts, questions, source, said_on=None):
    llm = FakeLLMByWho({POSTS: posts, QUESTIONS: questions})
    context = newsroom_context(llm, source)
    return build_stat_review().invoke(
        {"post": post, "said_on": said_on}, run_config(), context=context
    )


# Day 108: the verdict in words


def test_words_that_say_another_verdict_are_sent_back():
    lie = Finding(
        agent="writer", claims=(), template="This stat is true, but only from 2019."
    )
    failures = check_c4(lie, Context(verdict=UMPIRES_CALL))
    assert failures and "but the words say 'true'" in failures[0].reason
    honest = Finding(agent="writer", claims=(), template="This stat is not true.")
    assert check_c4(honest, Context(verdict=OVERTURNED)) == []
    assert contradicting("a cherry-picked number", STANDS) == ["cherry-picked"]
    # Version 4 has no verdict: the rule is off
    assert check_c4(lie, Context()) == []


# Day 109: Stat Review end to end


def test_a_post_with_three_claims():
    post = (
        "Kohli averages 52 in T20s. Kohli has 9000 runs in T20s. Since 2019, Kohli "
        "averages over 60 in T20s. Unreal!"
    )
    source = engines(
        ("batting_average", KOHLI, Fact(value=52.3, n=300)),
        ("runs", KOHLI, Fact(value=8500.0, n=6300)),
        ("batting_average", kohli(since="2019"), Fact(value=61.2, n=90)),
        ("batting_average", kohli(since="2018"), Fact(value=49.0, n=110)),
        ("batting_average", kohli(since="2020"), Fact(value=52.3, n=80)),
        ("batting_average", kohli(since="2017"), Fact(value=48.0, n=130)),
        ("batting_average", kohli(since="2021"), Fact(value=55.0, n=60)),
    )
    state = review(
        post,
        [
            split(
                one("Kohli averages 52 in T20s", "batting_average", "value", "52"),
                one("Kohli has 9000 runs in T20s", "runs", "value", "9000"),
                one(
                    "Since 2019, Kohli averages over 60 in T20s",
                    "batting_average",
                    "over",
                    "60",
                ),
                set_aside=["Unreal!"],
            )
        ],
        [reading(), reading(), reading(since="2019")],
        source,
    )
    verdicts = []
    for each in state["verdicts"]:
        verdicts.append(each.verdict)
    assert verdicts == [STANDS, OVERTURNED, UMPIRES_CALL]
    answer = state["answer"]
    assert answer.splitlines()[0] == "I read this post as 3 claim(s):"
    assert 'k1: "Kohli averages 52 in T20s": Stands.' in answer
    assert 'k2: "Kohli has 9000 runs in T20s": Overturned.' in answer
    assert "Counted: 8500 (V Kohli, T20)." in answer
    assert 'k3: "Since 2019, Kohli averages over 60 in T20s": Umpire\'s call.' in answer
    assert "It breaks from 2018: 49.00." in answer
    assert "A fairer version: over 50." in answer
    assert 'Set aside, nothing to count: "Unreal!".' in answer
    assert "Receipts:" in answer
    assert state["model_calls"] == 4  # the post, then each claim's subject


def test_ipl_and_bpl_claims_old_claims_and_out_of_date_ones():
    # the claims never say "T20", so the reader leaves the format out (it was not said)
    ipl = CricketSubject(player="V Kohli", competition="Indian Premier League")
    bpl = CricketSubject(player="V Kohli", competition="Bangladesh Premier League")
    post = (
        "Kohli has over 7000 runs in the IPL. Kohli has over 300 runs in the BPL. "
        "Kohli had over 50 runs in T20s before 1999."
    )
    source = engines(
        ("runs", ipl, Fact(value=7263.0, n=5600)),
        ("runs", bpl, Fact(value=280.0, n=210)),
        ("runs", kohli(before="2024-05-01"), Fact(value=7300.0, n=5500)),
    )
    state = review(
        post,
        [
            split(
                one("Kohli has over 7000 runs in the IPL", "runs", "over", "7000"),
                one("Kohli has over 300 runs in the BPL", "runs", "over", "300"),
                one("Kohli had over 50 runs in T20s before 1999", "runs", "over", "50"),
            )
        ],
        [
            reading(competition="IPL", match_format=None),
            reading(competition="BPL", match_format=None),
            reading(before="1999"),
        ],
        source,
    )
    verdicts = []
    for each in state["verdicts"]:
        verdicts.append(each.verdict)
    assert verdicts == [STANDS, OVERTURNED, "cant_review"]
    assert "in the Indian Premier League" in state["answer"]
    assert (
        "Why: the claim is about matches before our data begins (2003)."
        in state["answer"]
    )


def test_true_when_said_and_not_now():
    now = Fact(value=7100.0, n=5600)
    source = engines(
        ("runs", KOHLI, now),
        ("runs", kohli(before="2024-05-01"), Fact(value=7300.0, n=5500)),
    )
    state = review(
        "Kohli has over 7200 runs in T20s.",
        [split(one("Kohli has over 7200 runs in T20s", "runs", "over", "7200"))],
        [reading()],
        source,
        said_on="2024-05-01",
    )
    assert state["verdicts"][0].verdict == OVERTURNED
    assert "It was true on 2024-05-01, and is not now." in state["answer"]


def test_a_post_with_nothing_to_check():
    state = review("What a match!", [split(set_aside=["What a match!"])], [], engines())
    assert (
        state["answer"].splitlines()[0] == "I found no claim I can check in this post."
    )
