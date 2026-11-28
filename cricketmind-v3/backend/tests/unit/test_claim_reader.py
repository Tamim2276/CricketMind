"""Day 100: the Reader for claims, with a scripted fake. A post with three claims; a
sentence with nothing to check; words or numbers the post never had; a vague date asked
back. Every claim and number is made up."""

import json

from cricketmind_v3.application.control.claim_reader import (
    MAX_CLAIMS,
    claim_read_back,
    read_claims,
)
from cricketmind_v3.application.ports import FakeLLMByWho, LLMError
from cricketmind_v3.domain.claim_review import OVER, VALUE
from tests.world import BUMRAH_PLAYER, KOHLI_PLAYER, NAMES, reading

POSTS = "You read cricket posts"
QUESTIONS = "You read cricket questions"
PLAYERS = (KOHLI_PLAYER, BUMRAH_PLAYER)


def one(words, metric, kind, number=None, rank=None, other_words=None) -> dict:
    return {
        "words": words,
        "metric": metric,
        "kind": kind,
        "number": number,
        "rank": rank,
        "other_words": other_words,
    }


def split(*claims, set_aside=()) -> str:
    return json.dumps({"claims": list(claims), "set_aside": list(set_aside)})


def read(post, posts, questions, said_on=None):
    llm = FakeLLMByWho({POSTS: posts, QUESTIONS: questions})
    return read_claims(post, llm, PLAYERS, NAMES, said_on=said_on), llm


def test_a_post_with_three_claims_and_an_opinion():
    post = (
        "Kohli averages 52 in T20s. Kohli has 9000 runs in T20s. Kohli's strike rate is "
        "over 130 in T20s. What a legend!"
    )
    found, _ = read(
        post,
        [
            split(
                one("Kohli averages 52 in T20s", "batting_average", "value", "52"),
                one("Kohli has 9000 runs in T20s", "runs", "value", "9000"),
                one(
                    "Kohli's strike rate is over 130 in T20s",
                    "strike_rate",
                    "over",
                    "130",
                ),
                set_aside=["What a legend!"],
            )
        ],
        [reading(), reading(), reading()],
        said_on="2026-11-01",
    )
    assert found.by == "model"
    assert [claim.id for claim in found.claims] == ["k1", "k2", "k3"]
    assert found.claims[0].kind == VALUE and found.claims[2].kind == OVER
    assert found.claims[0].subject.player == "V Kohli"
    assert found.claims[1].said_on == "2026-11-01"
    assert found.set_aside == ("What a legend!",)
    assert (
        claim_read_back(found.claims[0]) == "k1: V Kohli, T20: batting average value 52"
    )


def test_words_or_numbers_the_post_never_had_are_refused():
    post = "Kohli averages 52 in T20s."
    found, _ = read(
        post,
        [
            split(
                one("Kohli averages 60 in Tests", "batting_average", "value", "60"),
                one("Kohli averages 52 in T20s", "batting_average", "value", "61"),
            )
        ],
        [],
    )
    assert found.claims == ()
    assert found.refused == (
        "'Kohli averages 60 in Tests': these words are not in the post",
        "'Kohli averages 52 in T20s': the number is not in the claim's words",
    )


def test_a_claim_nobody_can_check_is_refused_with_the_reason():
    post = "Kohli earns 15 crore a year."
    found, _ = read(
        post,
        [split(one("Kohli earns 15 crore a year", "runs", "value", "15"))],
        [reading(kind="cant_check", match_format=None)],
    )
    assert found.claims == ()
    assert "no ball-by-ball record holds" in found.refused[0]


def test_a_vague_date_is_asked_back():
    post = "Kohli scored 82 on 12 April in T20s."
    found, _ = read(
        post,
        [split(one("Kohli scored 82 on 12 April in T20s", "runs", "value", "82"))],
        [reading(date="2024-04-12")],
    )
    asks = found.readings[0].asks
    assert asks and asks[0].field == "date" and asks[0].why == "which year?"


def test_no_model_reads_nothing_and_says_so():
    found = read_claims("Kohli averages 52.", None, PLAYERS, NAMES)
    assert found.claims == () and found.by.startswith("no language model")


def test_a_reply_that_never_fits_reads_nothing():
    found, _ = read("Kohli averages 52.", [LLMError("bad"), LLMError("bad")], [])
    assert found.claims == () and "did not fit twice" in found.by


def test_at_most_five_claims_from_one_post():
    sentences = []
    claims = []
    for number in range(1, 8):
        words = f"Kohli has {number}000 runs in T20s"
        sentences.append(words)
        claims.append(one(words, "runs", "value", f"{number}000"))
    found, _ = read(". ".join(sentences), [split(*claims)], [reading()] * MAX_CLAIMS)
    assert len(found.claims) == MAX_CLAIMS
    assert found.refused == ("2 more claims: one post, five claims",)
