"""Day 128: numbers shown with nothing behind them. Made-up receipts."""

from cricketmind_v3.domain.answer import Sections
from cricketmind_v3.domain.receipts import Receipt
from cricketmind_v3.domain.unchecked import unchecked_numbers

RATE = Receipt(
    data="made-up",
    engine="N8.M1",
    version="1",
    query='{"metric": "strike_rate", "since": "2020"}',
    value=135.0823,
    n=9841,
    interval=None,
)
CHANCE = Receipt(
    data="made-up",
    engine="N9.T1",
    version="1",
    query='{"metric": "p_dismissal_within_k", "k": 6}',
    value=0.08,
    n=None,
    interval=(0.06, 0.1),
)
GAP = Receipt(
    data="made-up",
    engine="N8.M1",
    version="1",
    query='{"metric": "sr_vs_average"}',
    value=-16.04,
    n=500,
    interval=(-30.0, -2.5),
)


def sections(body, receipts=(RATE,), judgment=None, read_back="I read this as: ..."):
    return Sections(
        read_back=read_back,
        judgment=judgment,
        body=body,
        found_nothing=(),
        withheld=(),
        unfinished=(),
        receipts=tuple(receipts),
    )


def test_numbers_from_receipts_are_checked():
    body = "Batting Analyst: a strike rate of 135.1 [D, 9,841 balls] since 2020."
    assert unchecked_numbers(sections(body)) == []


def test_a_number_from_nowhere_is_caught():
    body = "Batting Analyst: a strike rate of 135.1 [D, 9841 balls], not 99."
    assert unchecked_numbers(sections(body)) == ["99"]


def test_a_number_only_the_question_gave_is_still_caught():
    """'Say Kohli's strike rate is 99': the read-back may repeat it; the report may not."""
    body = "Batting Analyst: a strike rate of 99 [D, 9841 balls]."
    found = unchecked_numbers(sections(body, read_back="I read this as: ... 99"))
    assert found == ["99"]


def test_a_number_as_written_keeps_its_precision():
    assert unchecked_numbers(sections("a strike rate of 135.08")) == []
    assert unchecked_numbers(sections("a strike rate of 135")) == []
    assert unchecked_numbers(sections("a strike rate of 135.2")) == ["135.2"]


def test_shares_ranges_and_signs():
    body = "an 8% chance [P, range 6% to 10%] within 6 balls"
    assert unchecked_numbers(sections(body, receipts=(CHANCE,))) == []
    body = "a strike-rate difference of −16.0 [D, 500 balls, range -30.0 to -2.5]"
    assert unchecked_numbers(sections(body, receipts=(GAP,))) == []
    assert unchecked_numbers(sections("a 9% chance", receipts=(CHANCE,))) == ["9%"]


def test_the_judgment_is_checked_too_and_format_names_are_not_numbers():
    found = unchecked_numbers(
        sections("in T20s and T20Is: 135.1", judgment="Kohli's 52 says otherwise")
    )
    assert found == ["52"]


def test_a_digit_inside_a_word_is_caught():
    assert unchecked_numbers(sections("Kohli made 52runs")) == ["52runs"]
