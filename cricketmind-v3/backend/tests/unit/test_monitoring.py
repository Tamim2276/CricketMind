"""Day 131: monitoring, on made-up trace rows: a sudden change raises an alert, and a
normal day raises none."""

from cricketmind_v3.application.operations.monitoring import (
    ROOT,
    alerts,
    day_numbers,
)

DAYS = ("2026-11-20", "2026-11-21", "2026-11-22", "2026-11-23", "2026-11-24")
TODAY = "2026-11-25"


def run_rows(trace, day, seconds=2.0, chats=4, tool_errors=0, crashed=False, **said):
    """One run as trace rows: its root, its model calls, its tool calls."""
    status = "UNSET"
    if crashed:
        status = "ERROR"
    attributes = {"cricketmind.question": "q"}
    for key, value in said.items():
        attributes[f"cricketmind.{key}"] = value
    root = {
        "trace": trace,
        "span": trace + "-root",
        "parent": "",
        "name": ROOT,
        "start": f"{day}T10:00:00.000+00:00",
        "ms": seconds * 1000,
        "status": status,
        "attributes": attributes,
        "events": [],
    }
    rows = [root]
    for number in range(chats):
        rows.append(child(trace, f"chat-{number}", "chat qwen2.5:7b", "UNSET"))
    for number in range(tool_errors):
        rows.append(child(trace, f"tool-{number}", "execute_tool count", "ERROR"))
    return rows


def child(trace, span, name, status):
    return {
        "trace": trace,
        "span": f"{trace}-{span}",
        "parent": trace + "-root",
        "name": name,
        "start": "2026-11-20T10:00:00.100+00:00",
        "ms": 1.0,
        "status": status,
        "attributes": {},
        "events": [],
    }


def history(runs_a_day=4) -> list[dict]:
    rows = []
    for day in DAYS:
        for number in range(runs_a_day):
            rows.extend(run_rows(f"{day}-{number}", day))
    return rows


def today_rows(count=4, **change) -> list[dict]:
    rows = []
    for number in range(count):
        rows.extend(run_rows(f"today-{number}", TODAY, **change))
    return rows


def metrics(found) -> list[str]:
    names = []
    for alert in found:
        names.append(alert.metric)
    return names


def test_the_days_numbers():
    days = day_numbers(history() + today_rows(withheld=1, replans=1))
    assert len(days) == 6 and days[0].runs == 4 and days[0].rate("seconds") == 2.0
    assert days[-1].counts["withheld"] == 4 and days[-1].rate("model_calls") == 4.0


def test_a_normal_day_raises_nothing():
    assert alerts(day_numbers(history() + today_rows()), TODAY) == []


def test_a_planted_fault_raises_an_alert_linked_to_its_traces():
    found = alerts(day_numbers(history() + today_rows(tool_errors=1)), TODAY)
    assert metrics(found) == ["tool_errors"]
    assert found[0].traces == ("today-0", "today-1", "today-2", "today-3")
    assert found[0].message.startswith("tool errors: 1.00 a run today, 0.00 before")


def test_a_crash_always_alerts_even_on_the_first_day():
    rows = run_rows("only", TODAY, crashed=True)
    found = alerts(day_numbers(rows), TODAY)
    assert metrics(found) == ["crashed"] and found[0].traces == ("only",)


def test_a_slow_day_alerts_and_names_the_slowest_runs():
    found = alerts(day_numbers(history() + today_rows(seconds=7.0)), TODAY)
    assert metrics(found) == ["seconds"]
    assert len(found[0].traces) == 4


def test_from_nothing_two_events_alert_and_one_does_not():
    rows = history() + run_rows("w1", TODAY, withheld=1) + today_rows(count=3)
    assert alerts(day_numbers(rows), TODAY) == []
    rows = history() + run_rows("w1", TODAY, withheld=2) + today_rows(count=3)
    found = alerts(day_numbers(rows), TODAY)
    assert metrics(found) == ["withheld"] and found[0].traces == ("w1",)


def test_twice_the_usual_rate_alerts():
    rows = []
    for day in DAYS:
        rows.extend(run_rows(f"{day}-a", day, regenerated=1))
        for number in range(3):
            rows.extend(run_rows(f"{day}-{number}", day))
    rows.extend(today_rows(count=4, regenerated=1))  # 1 a run, against 0.25
    assert metrics(alerts(day_numbers(rows), TODAY)) == ["regenerated"]


def test_too_few_runs_or_days_to_judge_a_rate():
    assert (
        alerts(day_numbers(history() + today_rows(count=2, seconds=9.0)), TODAY) == []
    )
    rows = []
    for day in DAYS[:2]:
        rows.extend(run_rows(day, day))
    rows.extend(today_rows(seconds=9.0))
    assert alerts(day_numbers(rows), TODAY) == []  # two earlier days are not enough
