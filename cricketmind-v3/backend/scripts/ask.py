"""Ask CricketMind one question in the terminal (Day 79, M3; the newsroom since Day 95).

It refuses to run until the exam is locked (D-070). Run from backend/, with Ollama running
and no CricShot training on the GPU:
    uv run python scripts/ask.py ../data/cricket.duckdb qwen2.5:7b "What is LBW?"
Add --fixed at the end to ask Version 4's fixed workflow instead (Baseline 4).
"""

import sys
from pathlib import Path

import duckdb

from cricketmind_v3.application.fixed_workflow.build import build_graph
from cricketmind_v3.infrastructure.langchain_llm import LangChainLLM
from cricketmind_v3.infrastructure.local_traces import local_tracer
from cricketmind_v3.pipeline.lock_exam import require_locked_exam
from cricketmind_v3.pipeline.real_runs import (
    live_context,
    newsroom_context,
    newsroom_run,
)

SAVED = Path(__file__).resolve().parents[2] / "data" / "newsroom_runs.db"


def main(database: str, model: str, question: str, *flags: str) -> None:
    require_locked_exam()
    db = duckdb.connect(database, read_only=True)
    llm = LangChainLLM(model)  # the door that stayed (D-024)
    if "--fixed" in flags:
        state = build_graph().invoke(
            {"question": question, "clip": None}, context=live_context(db, llm)
        )
        print(state["answer"])
    else:
        tracer, provider = local_tracer(SAVED.parent / "traces")  # Day 130
        newsroom_run(question, newsroom_context(db, llm, tracer, model), SAVED)
        provider.shutdown()
    db.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
