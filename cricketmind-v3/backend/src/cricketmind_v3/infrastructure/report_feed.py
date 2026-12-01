"""The match reports as an RSS feed (Day 140): any feed reader can follow the BPL and the
IPL, report by report. Each item links to the report's page on the API."""

import datetime
from email.utils import format_datetime
from xml.sax.saxutils import escape


def report_body(report: dict) -> str:
    lines = []
    for line in report["lines"]:
        lines.append(line["text"])
    return "\n".join(lines)


def rss(reports: list[dict], base: str = "http://localhost:8000") -> str:
    items = []
    for report in reports:
        match = report["match"]
        title = f"{match['team1']} v {match['team2']}"
        if match["competition"]:
            title += f", {match['competition']}"
        day = datetime.date.fromisoformat(match["date"])
        published = format_datetime(
            datetime.datetime(day.year, day.month, day.day, tzinfo=datetime.UTC)
        )
        link = f"{base}/api/match-reports/{match['match_id']}"
        items.append(
            "<item>"
            f"<title>{escape(title)}</title>"
            f"<link>{escape(link)}</link>"
            f'<guid isPermaLink="false">cricketmind-{escape(match["match_id"])}</guid>'
            f"<pubDate>{published}</pubDate>"
            f"<description>{escape(report_body(report))}</description>"
            "</item>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<rss version="2.0"><channel>'
        "<title>CricketMind match reports</title>"
        f"<link>{escape(base)}/api/match-reports</link>"
        "<description>Checked match reports: every number with its receipt.</description>"
        + "".join(items)
        + "</channel></rss>\n"
    )
