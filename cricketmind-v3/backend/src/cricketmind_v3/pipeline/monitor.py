"""The monitor (Day 131): the daily numbers and the alerts, read from the traces. The
scheduler runs it every hour; by hand, from backend/:
    uv run python -m cricketmind_v3.pipeline.monitor

It writes data/monitor/days.json (each day's numbers, written whole every time) and adds
each new alert to data/monitor/alerts.jsonl once, so running it twice adds nothing.
"""

import dataclasses
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from cricketmind_v3.application.operations.monitoring import (
    COUNTED,
    WINDOW,
    Alert,
    Day,
    alerts,
    day_numbers,
)
from cricketmind_v3.infrastructure.local_traces import read_spans


def read_alerts(folder: Path) -> list[dict]:
    path = Path(folder) / "alerts.jsonl"
    if not path.exists():
        return []
    found = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            found.append(json.loads(line))
    return found


def _write_whole(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def monitor_now(
    traces: Path, folder: Path, day: str | None = None, say=print
) -> tuple[list[Day], list[Alert]]:
    """The numbers of the last days, and the alerts not raised before."""
    if day is None:
        day = datetime.now(UTC).date().isoformat()
    days = day_numbers(read_spans(traces, last_days=WINDOW + 1))
    rows = []
    for each in days:
        rows.append(dataclasses.asdict(each))
    _write_whole(Path(folder) / "days.json", json.dumps(rows, indent=2))
    raised = set()
    for old in read_alerts(folder):
        raised.add((old["day"], old["metric"]))
    new = []
    for alert in alerts(days, day):
        if (alert.day, alert.metric) in raised:
            continue  # raised once already
        new.append(alert)
    if new:
        with open(Path(folder) / "alerts.jsonl", "a", encoding="utf-8") as out:
            for alert in new:
                out.write(json.dumps(dataclasses.asdict(alert)) + "\n")
    for alert in new:
        shown = ", ".join(alert.traces)
        say(f"ALERT {alert.day}: {alert.message}. Traces: {shown}")
    return days, new


def table(days: list[Day]) -> list[str]:
    """The last days, one line each."""
    lines = ["day         runs  " + "  ".join(COUNTED) + "  seconds  model_calls"]
    for day in days[-WINDOW:]:
        cells = [f"{day.day}  {day.runs:4}"]
        for metric in COUNTED:
            cells.append(f"{day.counts[metric]:{len(metric)}}")
        cells.append(f"{day.rate('seconds'):7.1f}")
        cells.append(f"{day.rate('model_calls'):11.1f}")
        lines.append("  ".join(cells))
    return lines


def main(arguments: list[str]) -> int:
    from cricketmind_v3.api.settings import load_settings

    settings = load_settings()
    days, new = monitor_now(settings.traces, settings.monitor)
    for line in table(days):
        print(line)
    if not new:
        print("no new alerts")
    for alert in read_alerts(settings.monitor)[-10:]:
        print(
            f"{alert['day']}  {alert['message']}  traces: {', '.join(alert['traces'])}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
