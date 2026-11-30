"""Day 131, end to end: earlier days kept as traces; today the engine breaks (a planted
fault) on real runs of the newsroom (the fake world); the monitor raises an alert that
names today's traces, and raises it once."""

import json
from datetime import UTC, datetime, timedelta

from cricketmind_v3.infrastructure.local_traces import JsonLinesExporter
from cricketmind_v3.pipeline.monitor import monitor_now, read_alerts, table
from tests.unit.test_monitoring import run_rows
from tests.unit.test_tracing import batting_model, traced_run


class BrokenEngine:
    """The planted fault: the database file cannot be read."""

    def fact(self, metric, subject, clip_id=None):
        raise ConnectionError("the database file is locked")


def quiet(line: str) -> None:
    pass


def test_a_planted_fault_raises_an_alert_once(tmp_path):
    traces = tmp_path / "traces"
    traces.mkdir()
    today = datetime.now(UTC).date()
    for back in range(5, 0, -1):  # five normal days before today
        day = (today - timedelta(days=back)).isoformat()
        lines = []
        for number in range(4):
            for row in run_rows(f"{day}-{number}", day):
                lines.append(json.dumps(row) + "\n")
        with open(traces / f"{day}.jsonl", "w", encoding="utf-8") as out:
            out.writelines(lines)
    for _ in range(3):  # today: three questions, and the engine is broken
        try:
            traced_run(batting_model(), BrokenEngine(), JsonLinesExporter(traces))
        except ConnectionError:
            pass  # the run crashed: the API marks such a job failed

    said = []
    days, new = monitor_now(traces, tmp_path / "monitor", say=said.append)
    metrics = []
    for alert in new:
        metrics.append(alert.metric)
    assert sorted(metrics) == ["crashed", "tool_errors"]
    assert days[-1].runs == 3 and days[-1].counts["tool_errors"] == 3
    assert len(new[0].traces) == 3  # the three runs, to read with scripts/trace.py
    assert said[0].startswith("ALERT ")
    assert (tmp_path / "monitor" / "days.json").exists()
    assert table(days)[0].startswith("day ")

    _days, again = monitor_now(traces, tmp_path / "monitor", say=quiet)
    assert again == []  # running twice adds nothing
    assert len(read_alerts(tmp_path / "monitor")) == 2
