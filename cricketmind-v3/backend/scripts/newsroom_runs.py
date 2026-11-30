"""Days 96 and 97: the newsroom (Architecture v5) on practice questions, with the real
model. Day 96: the five questions of Day 67; Day 97: the ten of Day 78.

It refuses to run until the exam is locked (D-070). Run from backend/, with Ollama running
and no CricShot training on the GPU:
    uv run python scripts/newsroom_runs.py ../data/cricket.duckdb qwen2.5:7b 96
    uv run python scripts/newsroom_runs.py ../data/cricket.duckdb qwen2.5:7b 97

Results go to thesis/results/day96_newsroom.jsonl (or day97_...) as they come. Every run
is also saved after every step, so after a power cut run the same command again: a
question half done resumes, and a finished one is skipped. To run again after changing a
prompt, give the results another name as a fourth argument. Every step is traced to
data/traces (Day 130): read one with scripts/trace.py.
"""

import sys
from pathlib import Path

import duckdb

from cricketmind_v3.infrastructure.langchain_llm import LangChainLLM
from cricketmind_v3.infrastructure.local_traces import local_tracer
from cricketmind_v3.pipeline.lock_exam import require_locked_exam
from cricketmind_v3.pipeline.real_runs import (
    newsroom_context,
    newsroom_run,
    read_questions,
    run_all,
)

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT / "thesis"
QUESTIONS = {
    "96": THESIS / "practice" / "day67_questions.txt",
    "97": THESIS / "practice" / "day78_questions.txt",
}


def main(database: str, model: str, day: str, name: str | None = None) -> None:
    require_locked_exam()
    if day not in QUESTIONS:
        raise SystemExit("the day is 96 or 97")
    name = name or f"day{day}_newsroom"
    out = THESIS / "results" / f"{name}.jsonl"
    saved = ROOT / "data" / f"{name}_steps.db"
    db = duckdb.connect(database, read_only=True)
    tracer, provider = local_tracer(ROOT / "data" / "traces")
    # the door that stayed (D-024)
    context = newsroom_context(db, LangChainLLM(model), tracer, model)

    def run_one(question: str) -> dict:
        return newsroom_run(question, context, saved)

    ran = run_all(read_questions(QUESTIONS[day]), out, run_one)
    provider.shutdown()
    db.close()
    print(f"\n{ran} questions run. Results: {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
