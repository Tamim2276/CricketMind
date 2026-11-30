"""Read one question's trace, step by step (Day 130).

Run from backend/:
    uv run python scripts/trace.py              the latest question
    uv run python scripts/trace.py 4bf92f35     the trace whose id starts so
    uv run python scripts/trace.py --list       the latest questions and their traces
"""

import sys

from cricketmind_v3.api.settings import load_settings
from cricketmind_v3.infrastructure.local_traces import read_spans, trace_tree


def questions(rows: list[dict]) -> list[dict]:
    """The root span of each question, oldest first."""
    found = []
    for row in rows:
        if row["parent"] == "" and "cricketmind.question" in row["attributes"]:
            found.append(row)
    return found


def main(arguments: list[str]) -> int:
    rows = read_spans(load_settings().traces)
    roots = questions(rows)
    if not roots:
        print("no traces yet")
        return 1
    if arguments and arguments[0] == "--list":
        for root in roots[-20:]:
            question = root["attributes"]["cricketmind.question"]
            print(
                f"{root['trace'][:8]}  {root['start']}  {root['ms']:>9} ms  {question}"
            )
        return 0
    trace_id = roots[-1]["trace"]
    if arguments:
        trace_id = arguments[0]
    for line in trace_tree(rows, trace_id):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
