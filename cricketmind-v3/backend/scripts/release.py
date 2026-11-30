"""The evaluation gate (Day 129): judge the prompts and the model in use now as a release.

Run from backend/:
    uv run python scripts/release.py check           with the demo model (the checks only)
    uv run python scripts/release.py check --real    with the real model (after the exam
                                                     lock; long, and resumable)
    uv run python scripts/release.py restore         the last passing release, back
    uv run python scripts/release.py list

A release that catches fewer lies, stops more correct findings, shows an unchecked
number or crashes is refused (exit code 1). The live app starts only on a release that
passed. The practice questions are Days 67 and 78's; the locked exam is never read.
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from cricketmind_v3.api.settings import load_settings
from cricketmind_v3.application.operations.evaluation import (
    Scores,
    harness_scores,
    practice_scores,
    summary,
)
from cricketmind_v3.application.operations.releases import PASSED, judged
from cricketmind_v3.infrastructure.demo import demo_context
from cricketmind_v3.infrastructure.prompt_files import PROMPTS
from cricketmind_v3.infrastructure.release_store import (
    ReleaseStore,
    current_release,
)
from cricketmind_v3.pipeline.real_runs import practice_questions


def resumable_scores(questions, make_context, pending: Path) -> Scores:
    """The practice questions one at a time, each result saved as it is made, so a
    power cut costs one question, not the run."""
    done = {}
    if pending.exists():
        for line in pending.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["question"]] = row
    pending.parent.mkdir(parents=True, exist_ok=True)
    for question in questions:
        if question in done:
            continue
        unchecked, crashed, answered = practice_scores([question], make_context)
        row = {
            "question": question,
            "unchecked": list(unchecked),
            "crashed": list(crashed),
            "answered": answered,
        }
        with open(pending, "a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")
            out.flush()
            os.fsync(out.fileno())
        done[question] = row
        print(f"   {len(done)} of {len(questions)}: {question}", flush=True)
    unchecked = []
    crashed = []
    answered = 0
    for question in questions:
        row = done[question]
        unchecked.extend(row["unchecked"])
        crashed.extend(row["crashed"])
        answered += row["answered"]
    caught, stopped, controls = harness_scores()
    return Scores(
        lies_caught=caught,
        correct_stopped=stopped,
        controls=controls,
        unchecked=tuple(unchecked),
        questions=len(questions),
        crashed=tuple(crashed),
        answered=answered,
    )


def real_context_maker(settings):
    """The real data and the local model: only after the exam is locked (D-070)."""
    import duckdb

    from cricketmind_v3.infrastructure.langchain_llm import LangChainLLM
    from cricketmind_v3.infrastructure.snapshots import Snapshots
    from cricketmind_v3.pipeline.lock_exam import require_locked_exam
    from cricketmind_v3.pipeline.real_runs import newsroom_context

    require_locked_exam()
    database = Snapshots(settings.snapshots).live_database(settings.database)
    db = duckdb.connect(str(database), read_only=True)
    llm = LangChainLLM(settings.model)

    def make_context():
        return newsroom_context(db.cursor(), llm)

    return make_context


def check(real: bool) -> int:
    settings = load_settings()
    store = ReleaseStore(settings.releases)
    release_id, files, prompts = current_release(PROMPTS, settings.model)
    scored_with = "demo"
    if real:
        scored_with = settings.model
    known = store.get(release_id)
    if known is not None and known.status == PASSED and known.scored_with != "demo":
        print(f"release {release_id} passed with the real model on {known.made}")
        return 0
    if known is not None and known.status == PASSED and not real:
        print(f"release {release_id} passed (with the demo model) on {known.made}")
        return 0
    print(f"release {release_id}: {len(prompts)} prompt files, model {settings.model}")
    make_context = demo_context
    mode = "demo"
    if real:
        make_context = real_context_maker(settings)
        mode = "real"
    pending = settings.releases / f"pending-{release_id}-{mode}.jsonl"
    scores = resumable_scores(practice_questions(), make_context, pending)
    last = store.last_passing(other_than=release_id)  # judged again: not itself
    made = datetime.now(UTC).isoformat(timespec="seconds")
    release = judged(prompts, settings.model, scores, scored_with, last, made)
    store.record(release, files)
    pending.unlink(missing_ok=True)
    print(f"   {summary(scores)}")
    if release.status == PASSED:
        print(f"release {release_id}: PASSED")
        return 0
    for problem in release.why:
        print(f"   {problem}")
    print(f"release {release_id}: REFUSED. To go back: scripts/release.py restore")
    return 1


def restore(release_id: str | None) -> int:
    settings = load_settings()
    store = ReleaseStore(settings.releases)
    target = None
    if release_id:
        target = store.get(release_id)
    else:
        target = store.last_passing()
    if target is None or target.status != PASSED:
        print("no passing release to restore")
        return 1
    changed = store.restore(target.id, PROMPTS)
    print(f"restored release {target.id}: {len(changed)} prompt files changed")
    for name in changed:
        print(f"   {name}")
    if target.model != settings.model:
        print(f"its model was {target.model}: set CRICKETMIND_MODEL={target.model}")
    return 0


def show() -> int:
    for release in ReleaseStore(load_settings().releases).all():
        print(
            f"{release.id}  {release.status:8}  {release.made}  model {release.model}"
            f"  scored with {release.scored_with}  lies {len(release.lies_caught)}"
            f"  stopped {release.correct_stopped}  unchecked {release.unchecked}"
            f"  answered {release.answered} of {release.questions}"
        )
    return 0


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description="The evaluation gate.")
    parser.add_argument("action", choices=("check", "restore", "list"))
    parser.add_argument("release", nargs="?", help="restore: which release")
    parser.add_argument("--real", action="store_true", help="check with the real model")
    options = parser.parse_args(arguments)
    if options.action == "check":
        return check(options.real)
    if options.action == "restore":
        return restore(options.release)
    return show()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
