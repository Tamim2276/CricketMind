"""The API in fake mode (Day 125): a real server, but with made-up engines and a tiny demo
model, so the website can be built and tested with no database, no Ollama and no GPU
(Phase 7's tests run against it). Every number here is made up, and says so.

    uv run uvicorn cricketmind_v3.api.fake_mode:app --port 8000

The demo world itself lives in infrastructure/demo.py (the build uses it too).
"""

import tempfile
from pathlib import Path

from cricketmind_v3.api.main import create_app
from cricketmind_v3.infrastructure.checkpoints import FileSaver
from cricketmind_v3.infrastructure.container import Container
from cricketmind_v3.infrastructure.demo import (
    MADE_UP,
    PLAYERS,
    DemoModel,
    demo_context,
    fake_engines,
)
from cricketmind_v3.infrastructure.sqlite_reports import ReportStore

__all__ = ["MADE_UP", "PLAYERS", "DemoModel", "app", "fake_container", "fake_engines"]


def fake_container(folder: Path) -> Container:
    """Everything made up, under one folder: runs, reports and clips."""
    folder.mkdir(parents=True, exist_ok=True)
    context = demo_context(ask_back=True)
    saver = FileSaver(folder / "runs.pkl")

    def make_context():
        return context  # made-up engines hold no cursors: one context serves every run

    def the_saver():
        return saver

    return Container(
        make_context=make_context,
        make_checkpointer=the_saver,
        players=PLAYERS,
        clips=folder / "clips",
        max_clip_bytes=50 * 1024 * 1024,
        origins=("http://localhost:5173",),
        reports=ReportStore(folder / "reports.db"),
        release="demo",  # the demo model: not a release of the real system
    )


app = create_app(fake_container(Path(tempfile.mkdtemp(prefix="cricketmind-fake-"))))
