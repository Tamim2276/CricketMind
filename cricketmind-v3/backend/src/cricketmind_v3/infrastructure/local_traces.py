"""Traces kept on this laptop (Day 130): OpenTelemetry's SDK, writing every finished span
as one line of JSON in data/traces/<day>.jsonl. Nothing is sent anywhere. Each span is
written when it ends, so a power cut loses at most the spans still open.
"""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)


def as_time(nanoseconds: int | None) -> str:
    if nanoseconds is None:
        return ""
    moment = datetime.fromtimestamp(nanoseconds / 1e9, UTC)
    return moment.isoformat(timespec="milliseconds")


def span_row(span: ReadableSpan) -> dict:
    """One span as plain data: who, what, when, how long, how it ended."""
    parent = ""
    if span.parent is not None:
        parent = format(span.parent.span_id, "016x")
    took = 0.0
    if span.start_time is not None and span.end_time is not None:
        took = (span.end_time - span.start_time) / 1e6
    events = []
    for event in span.events:
        events.append({"name": event.name, "attributes": dict(event.attributes or {})})
    return {
        "trace": format(span.context.trace_id, "032x"),
        "span": format(span.context.span_id, "016x"),
        "parent": parent,
        "name": span.name,
        "start": as_time(span.start_time),
        "ms": round(took, 1),
        "status": span.status.status_code.name,
        "attributes": dict(span.attributes or {}),
        "events": events,
    }


class JsonLinesExporter(SpanExporter):
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.folder.mkdir(parents=True, exist_ok=True)
        day = datetime.now(UTC).date().isoformat()
        with open(self.folder / f"{day}.jsonl", "a", encoding="utf-8") as out:
            out.writelines(
                json.dumps(span_row(span), default=str) + "\n" for span in spans
            )
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def local_tracer(folder: Path):
    """A tracer whose spans go to the folder, and its provider (shut it at the end)."""
    provider = TracerProvider(resource=Resource.create({"service.name": "cricketmind"}))
    provider.add_span_processor(SimpleSpanProcessor(JsonLinesExporter(folder)))
    return provider.get_tracer("cricketmind"), provider


def read_spans(folder: Path, last_days: int | None = None) -> list[dict]:
    """Every span kept (or the last few days' files), oldest first."""
    files = sorted(Path(folder).glob("*.jsonl"))  # one a day, named by the day
    if last_days is not None:
        files = files[-last_days:]
    rows = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def trace_tree(rows: list[dict], trace_id: str) -> list[str]:
    """One trace, step by step: each span under its parent, in the order it started."""
    spans = []
    for row in rows:
        if row["trace"].startswith(trace_id):
            spans.append(row)
    spans.sort(key=start_of)
    children = {}
    for row in spans:
        children.setdefault(row["parent"], []).append(row)
    known = set()
    for row in spans:
        known.add(row["span"])
    lines = []
    for row in spans:
        if row["parent"] == "" or row["parent"] not in known:
            _walk(row, children, 0, lines)
    return lines


def start_of(row: dict) -> str:
    return row["start"]


def _walk(row: dict, children: dict, depth: int, lines: list[str]) -> None:
    detail = []
    for key in (
        "cricketmind.metric",
        "cricketmind.found",
        "cricketmind.form",
        "cricketmind.check.passed",
        "cricketmind.paused",
    ):
        if key in row["attributes"]:
            detail.append(f"{key.split('.')[-1]}={row['attributes'][key]}")
    status = ""
    if row["status"] == "ERROR":
        status = " ERROR"
    extra = ""
    if detail:
        extra = "  (" + ", ".join(detail) + ")"
    lines.append(f"{'  ' * depth}{row['name']}  {row['ms']} ms{status}{extra}")
    for child in children.get(row["span"], []):
        _walk(child, children, depth + 1, lines)
