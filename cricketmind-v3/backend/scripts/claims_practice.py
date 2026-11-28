"""Day 112: Stat Review on the 40 practice claims, with the real model.

It refuses to run until the exam is locked (D-070) and CricClaims is locked (D-098): the
lock refuses any practice claim the friends also chose, so nothing tuned here can touch
the locked set. Run from backend/, with Ollama running:
    uv run python scripts/claims_practice.py ../data/cricket.duckdb qwen2.5:7b

Results go to thesis/results/day112_claims.jsonl as they come; after a power cut, run it
again: a finished claim is skipped.
"""

import sys
from pathlib import Path

import duckdb

from cricketmind_v3.application.newsroom.build import run_config
from cricketmind_v3.application.newsroom.review_build import build_stat_review
from cricketmind_v3.infrastructure.duckdb_ranks import DuckDBShortlist
from cricketmind_v3.infrastructure.langchain_llm import LangChainLLM
from cricketmind_v3.pipeline.lock_claims import ClaimsLockedError, claims_are_locked
from cricketmind_v3.pipeline.lock_exam import require_locked_exam
from cricketmind_v3.pipeline.real_runs import newsroom_context, run_all

ROOT = Path(__file__).resolve().parents[2]
PRACTICE = ROOT / "thesis" / "practice" / "day112_claims.txt"


def practice_claims() -> list[str]:
    claims = []
    for line in PRACTICE.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            claims.append(line.split("|")[0].strip())
    return claims


def main(database: str, model: str, name: str = "day112_claims") -> None:
    require_locked_exam()
    if not claims_are_locked():
        raise ClaimsLockedError("lock CricClaims first (Day 99)")
    out = ROOT / "thesis" / "results" / f"{name}.jsonl"
    db = duckdb.connect(database, read_only=True)
    context = newsroom_context(db, LangChainLLM(model))
    context = context.__class__(
        **{**context.__dict__, "shortlist": DuckDBShortlist(db.cursor())}
    )
    graph = build_stat_review()

    def run_one(claim: str) -> dict:
        state = graph.invoke({"post": claim}, run_config(), context=context)
        print(f"\n{state['answer']}")
        verdicts = []
        for each in state.get("verdicts", ()):
            verdicts.append(
                {"id": each.claim.id, "verdict": each.verdict, "share": each.share}
            )
        return {
            "answer": state["answer"],
            "verdicts": verdicts,
            "model_calls": state.get("model_calls", 0),
        }

    ran = run_all(practice_claims(), out, run_one)
    db.close()
    print(f"\n{ran} claims reviewed. Results: {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
