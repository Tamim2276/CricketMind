"""Draw the graph as it stands today, from the real code (Day 55).

Run from backend/, with the day's number:
    uv run python scripts/draw_graph.py 95
From Day 80 it draws the newsroom (Architecture v5); add --fixed to draw Version 4's
fixed workflow, the fallback and Baseline 4. Writes docs/graph/dayN.md. GitHub draws it,
and so does VS Code with the "Markdown Preview Mermaid Support" extension.
"""

import sys
from pathlib import Path

from cricketmind_v3.application.fixed_workflow.build import build_graph
from cricketmind_v3.application.newsroom.build import build_newsroom

DOCS = Path(__file__).resolve().parents[2] / "docs" / "graph"
FIRST_NEWSROOM_DAY = 80


def main(day: str, *flags: str) -> None:
    fixed = "--fixed" in flags or int(day) < FIRST_NEWSROOM_DAY
    if fixed:
        picture = build_graph().get_graph().draw_mermaid()
        title = f"The fixed workflow on Day {day}"
        name = (
            f"day{day}_fixed.md" if int(day) >= FIRST_NEWSROOM_DAY else f"day{day}.md"
        )
    else:
        picture = build_newsroom().get_graph().draw_mermaid()
        title = f"The newsroom on Day {day}"
        name = f"day{day}.md"
    if not picture.endswith("\n"):
        picture += "\n"
    text = (
        f"# {title}\n\n"
        "Drawn from the code by `backend/scripts/draw_graph.py`; dotted arrows are "
        "branches.\n\n"
        "```mermaid\n" + picture + "```\n"
    )
    DOCS.mkdir(parents=True, exist_ok=True)
    path = DOCS / name
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
