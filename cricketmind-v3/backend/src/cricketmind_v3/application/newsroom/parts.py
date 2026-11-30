"""From the newsroom's notebook to the answer's parts: used by the web API (Day 114) and
by the evaluation (Day 128), so both read a run the same way."""

from cricketmind_v3.domain.answer import NewsroomParts


def parts_of(state: dict) -> NewsroomParts:
    return NewsroomParts(
        reading=state["reading"],
        report=state.get("report"),
        verified=state.get("verified", ()),
        withheld=state.get("withheld", ()),
        receipts=state.get("receipts", {}),
        found_nothing=state.get("found_nothing", ()),
        unfinished=state.get("unfinished", ()),
    )
