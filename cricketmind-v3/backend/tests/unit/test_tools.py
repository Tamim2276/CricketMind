"""Days 82-83: the tools as typed calls. The registry is checked at the start; a call
outside a specialist's allow-list is refused before it runs; a fact found once is never
counted again. Every number here is made up."""

from cricketmind_v3.application.evidence.engine_source import ENGINE_VERSIONS
from cricketmind_v3.application.evidence.tools import (
    capability,
    check_call,
    look_up,
    run_number_tool,
    widened,
)
from cricketmind_v3.application.ports import FakeFactSource
from cricketmind_v3.domain.facts import Fact
from cricketmind_v3.domain.names import Player
from cricketmind_v3.domain.receipts import Receipt, query_text
from cricketmind_v3.domain.render import METRICS
from cricketmind_v3.domain.specialists import SPECIALISTS
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.domain.tools import TOOLS, check_tools, rows_of, tool_for

KOHLI = CricketSubject(player="V Kohli", match_format="T20")
SPIN = CricketSubject(player="V Kohli", match_format="T20", bowler_type="spin")
BATTING = SPECIALISTS["batting"]
BOWLING = SPECIALISTS["bowling"]


def receipted(metric: str, subject: CricketSubject, value: float, n: int = 900) -> Fact:
    receipt = Receipt(
        data="a1b2c3",
        engine="N8.M1",
        version="1",
        query=query_text(metric, subject, None),
        value=value,
        n=n,
        interval=None,
    )
    return Fact(value=value, n=n, receipt=receipt)


class CountingSource(FakeFactSource):
    """A fake that also counts how often it was asked."""

    def __init__(self) -> None:
        super().__init__()
        self.asked = 0

    def fact(self, metric, subject, clip_id=None):
        self.asked += 1
        return super().fact(metric, subject, clip_id)


def every_source() -> set[str]:
    sources = set(ENGINE_VERSIONS)
    sources.add("N6")  # the clip's engine comes with Phase 8, as in check_the_menu
    return sources


def test_the_registry_is_whole():
    assert check_tools(every_source(), set(METRICS)) == []
    assert "strike_rate" in TOOLS["count"].metrics
    assert TOOLS["simulate"].metrics == rows_of("N9")
    assert tool_for("p_dismissal_within_k") == "simulate"
    assert tool_for("weight_transfer") == "perceive"
    assert tool_for("not a measure") is None


def test_a_tool_with_no_engine_stops_the_build():
    sources = every_source()
    sources.discard("N9.T1")
    problems = check_tools(sources, set(METRICS))
    assert "simulate: no engine provides N9.T1" in problems


def test_a_row_with_no_words_is_reported():
    words = set(METRICS)
    words.discard("economy")
    assert "count: the renderer has no words for economy" in check_tools(
        every_source(), words
    )


def test_a_count_files_its_fact_once():
    source = CountingSource()
    source.add("strike_rate", KOHLI, receipted("strike_rate", KOHLI, 135.1))
    first = run_number_tool("count", "strike_rate", KOHLI, source, "batting", [])
    assert first.entry is not None and first.new
    assert first.said == f"found {first.entry.id}"
    # the ledger has it: the engine is not asked again, whoever asks
    again = run_number_tool(
        "count", "strike_rate", KOHLI, source, "bowling", [first.entry]
    )
    assert again.entry is first.entry and not again.new
    assert source.asked == 1


def test_no_answer_and_no_receipt():
    source = FakeFactSource()
    nothing = run_number_tool("count", "runs", KOHLI, source, "batting", [])
    assert nothing.entry is None and nothing.said.startswith("no answer")
    source.add("runs", KOHLI, Fact(value=4000.0, n=3000))  # no receipt
    refused = run_number_tool("count", "runs", KOHLI, source, "batting", [])
    assert refused.entry is None and refused.said.startswith("refused")
    wrong_tool = run_number_tool("simulate", "runs", KOHLI, source, "batting", [])
    assert wrong_tool.said == "simulate does not compute runs"


def test_a_call_outside_the_allow_list_is_refused_before_it_runs():
    assert check_call(BATTING, "simulate", "p_dismissal_within_k", KOHLI) == (
        "simulate is not one of your tools: count, look_up, capability"
    )
    assert check_call(BATTING, "count", "wickets", KOHLI).startswith(
        "wickets is not one of your measures"
    )
    assert check_call(BATTING, "fly", None, KOHLI) == "there is no tool called 'fly'"
    assert (
        check_call(BATTING, "count", None, KOHLI)
        == "count needs a measure: say which one"
    )


def test_the_menu_rules_are_checked_too():
    # a measure that needs something the question never said
    assert check_call(BATTING, "count", "sr_difference", KOHLI) == (
        "sr_difference needs to know: shot, other_shot"
    )
    # a filter the measure cannot take: the Bowling Analyst must leave it out
    bowler = CricketSubject(bowler="JJ Bumrah", match_format="T20", bowler_type="pace")
    assert check_call(BOWLING, "count", "economy", bowler) == (
        "economy cannot be narrowed by: bowler_type; leave them out"
    )
    assert (
        check_call(BOWLING, "count", "economy", widened(bowler, ("bowler_type",)))
        is None
    )
    assert check_call(BATTING, "count", "strike_rate", SPIN) is None
    assert check_call(BATTING, "look_up", None, SPIN) is None


def test_widening_only_takes_filters_away():
    assert widened(SPIN, ("bowler_type",)) == KOHLI
    assert widened(SPIN, ()) == SPIN


def test_capability_says_what_fits():
    fits = capability(BATTING, SPIN)
    assert fits["strike_rate"] == ()
    assert "sr_difference" not in fits  # it needs two shots the question never named
    bowler = CricketSubject(bowler="JJ Bumrah", match_format="T20", bowler_type="pace")
    assert capability(BOWLING, bowler)["wickets"] == ("bowler_type",)
    assert capability(SPECIALISTS["knowledge"], SPIN) == {}


def test_look_up_finds_names_in_the_register():
    players = (
        Player(person_id="1", name="V Kohli", aliases=("Virat Kohli",), matches=600),
        Player(person_id="2", name="RG Sharma", aliases=("Rohit Sharma",), matches=550),
    )
    assert look_up("player", "Virat Kohli", players, (), ()) == ("V Kohli",)
    assert look_up("player", "Nobody Atall", players, (), ()) == ()
