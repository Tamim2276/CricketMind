"""Monitoring (Day 131): how the runs went, day by day, read from the traces; and an
alert when a number jumps.

For each day: runs, answers withheld, findings regenerated, replans, questions asked
back, tool errors, crashed runs, and the seconds and model calls of a run. An alert when
today's rate is at least twice the rate of the days before (at least three earlier days
with runs, and enough runs today to mean something); from nothing, two events are
enough; a crash or a tool error always alerts. Each alert names the traces behind it, to
read with scripts/trace.py. Days are UTC days, as the traces' times are.
"""

from dataclasses import dataclass

RATIO = 2.0  # "a sudden change": twice the earlier rate, or more
MIN_RUNS = 3  # runs today before a rate can alert
MIN_DAYS = 3  # earlier days with runs needed for a baseline
WINDOW = 7  # earlier days the baseline is taken over
FROM_NOTHING = 2  # events today when the earlier rate was nothing
SHOWN = 5  # traces named in an alert

COUNTED = (
    "withheld",
    "regenerated",
    "replans",
    "asked_back",
    "tool_errors",
    "crashed",
)
MEANS = ("seconds", "model_calls")
ALWAYS = ("tool_errors", "crashed")  # faults: one is enough
WORDS = {
    "withheld": "answers withheld",
    "regenerated": "findings regenerated",
    "replans": "replans",
    "asked_back": "questions asked back",
    "tool_errors": "tool errors",
    "crashed": "crashed runs",
    "seconds": "seconds a run",
    "model_calls": "model calls a run",
}
ROOT = "invoke_agent CricketMind"


@dataclass(frozen=True, kw_only=True)
class Day:
    day: str
    runs: int
    counts: dict[str, int]  # metric -> events that day
    traces: dict[str, tuple[str, ...]]  # metric -> the traces with that event
    seconds: float  # all runs together
    model_calls: int  # all runs together
    slowest: tuple[str, ...] = ()  # the slowest runs' traces

    def rate(self, metric: str) -> float:
        if self.runs == 0:
            return 0.0
        if metric == "seconds":
            return self.seconds / self.runs
        if metric == "model_calls":
            return self.model_calls / self.runs
        return self.counts[metric] / self.runs


@dataclass(frozen=True, kw_only=True)
class Alert:
    day: str
    metric: str
    today: float
    before: float
    message: str
    traces: tuple[str, ...]


def _run_numbers(spans: list[dict]) -> dict | None:
    """One run's numbers, from its spans; None while it has no finished root."""
    root = None
    for row in spans:
        if row["parent"] == "" and row["name"] == ROOT:
            root = row
    if root is None:
        return None
    attributes = root["attributes"]
    tool_errors = 0
    model_calls = 0
    for row in spans:
        if row["name"].startswith("execute_tool") and row["status"] == "ERROR":
            tool_errors += 1
        if row["name"].startswith("chat "):
            model_calls += 1
    crashed = 0
    if root["status"] == "ERROR":
        crashed = 1
    asked = 0
    if attributes.get("cricketmind.asking"):
        asked = 1
    return {
        "day": root["start"][:10],
        "trace": root["trace"],
        "seconds": root["ms"] / 1000,
        "model_calls": model_calls,
        "withheld": attributes.get("cricketmind.withheld", 0),
        "regenerated": attributes.get("cricketmind.regenerated", 0),
        "replans": attributes.get("cricketmind.replans", 0),
        "asked_back": asked,
        "tool_errors": tool_errors,
        "crashed": crashed,
    }


def day_numbers(rows: list[dict]) -> list[Day]:
    """Every day's numbers, oldest first."""
    by_trace = {}
    for row in rows:
        by_trace.setdefault(row["trace"], []).append(row)
    runs = []
    for spans in by_trace.values():
        numbers = _run_numbers(spans)
        if numbers is not None:
            runs.append(numbers)
    by_day = {}
    for run in runs:
        by_day.setdefault(run["day"], []).append(run)
    days = []
    for day in sorted(by_day):
        counts = {}
        traces = {}
        for metric in COUNTED:
            counts[metric] = 0
            traces[metric] = []
        seconds = 0.0
        model_calls = 0
        timed = []
        for run in by_day[day]:
            seconds += run["seconds"]
            model_calls += run["model_calls"]
            timed.append((run["seconds"], run["trace"]))
            for metric in COUNTED:
                if run[metric] > 0:
                    counts[metric] += run[metric]
                    traces[metric].append(run["trace"])
        timed.sort(reverse=True)
        slowest = []
        for _seconds, trace in timed[:SHOWN]:
            slowest.append(trace)
        frozen = {}
        for metric in COUNTED:
            frozen[metric] = tuple(traces[metric][:SHOWN])
        days.append(
            Day(
                day=day,
                runs=len(by_day[day]),
                counts=counts,
                traces=frozen,
                seconds=seconds,
                model_calls=model_calls,
                slowest=tuple(slowest),
            )
        )
    return days


def _alert(today: Day, metric: str, before: float, why: str) -> Alert:
    shown = today.slowest
    if metric in COUNTED:
        shown = today.traces[metric]
    now = today.rate(metric)
    return Alert(
        day=today.day,
        metric=metric,
        today=round(now, 3),
        before=round(before, 3),
        message=f"{WORDS[metric]}: {now:.2f} a run today, {before:.2f} before ({why})",
        traces=shown,
    )


def alerts(days: list[Day], day: str) -> list[Alert]:
    """What jumped on this day, against the days before it."""
    today = None
    earlier = []
    for each in days:
        if each.day == day:
            today = each
        elif each.day < day and each.runs > 0:
            earlier.append(each)
    if today is None or today.runs == 0:
        return []
    earlier = earlier[-WINDOW:]
    found = []
    for metric in ALWAYS:
        if today.counts[metric] > 0:
            found.append(_alert(today, metric, _mean(earlier, metric), "a fault"))
    if len(earlier) < MIN_DAYS or today.runs < MIN_RUNS:
        return found
    for metric in (*COUNTED, *MEANS):
        if metric in ALWAYS:
            continue
        before = _mean(earlier, metric)
        now = today.rate(metric)
        if metric in COUNTED and today.counts[metric] == 0:
            continue
        if before == 0:
            if today.counts.get(metric, 0) >= FROM_NOTHING:
                found.append(_alert(today, metric, before, "from nothing"))
        elif now >= RATIO * before:
            found.append(_alert(today, metric, before, f"{now / before:.1f} times"))
    return found


def _mean(days: list[Day], metric: str) -> float:
    if not days:
        return 0.0
    total = 0.0
    for day in days:
        total += day.rate(metric)
    return total / len(days)
