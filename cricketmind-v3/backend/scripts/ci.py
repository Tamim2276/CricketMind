"""The build (Day 128): what runs on every push, on GitHub and on this laptop alike.

Run from backend/:
    uv run python scripts/ci.py            everything
    uv run python scripts/ci.py --quick    without the full test suite

    1. ruff check: the code's rules
    2. ruff format --check: one way to lay the code out
    3. the tests (every one that needs a local file skips without it)
    4. the evaluation, with the demo model: the 8-lie harness, and the practice
       questions (Days 67 and 78) through the whole newsroom

Any problem fails the build (exit code 1). The demo world's numbers are made up; the
locked exam is never read here.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from cricketmind_v3.application.operations.evaluation import (
    build_problems,
    evaluate,
    summary,
)
from cricketmind_v3.infrastructure.demo import demo_context
from cricketmind_v3.pipeline.real_runs import practice_questions

BACKEND = Path(__file__).resolve().parents[1]


def run_step(name: str, command: list[str]) -> bool:
    print(f"== {name}: {' '.join(command)}", flush=True)
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"  # a stale .pyc must never pass a test
    started = time.time()
    finished = subprocess.run(command, cwd=BACKEND, env=environment, check=False)
    passed = finished.returncode == 0
    verdict = "passed"
    if not passed:
        verdict = "FAILED"
    print(f"== {name}: {verdict} ({time.time() - started:.0f} s)", flush=True)
    return passed


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description="The build: lint, tests, evaluation.")
    parser.add_argument("--quick", action="store_true", help="skip the test suite")
    options = parser.parse_args(arguments)
    python = sys.executable
    failed = []
    if not run_step("lint", [python, "-m", "ruff", "check", "."]):
        failed.append("lint")
    if not run_step("format", [python, "-m", "ruff", "format", "--check", "."]):
        failed.append("format")
    if not options.quick:
        tests = [python, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        if not run_step("tests", tests):
            failed.append("tests")
    print("== evaluation: the harness and the practice set, with the demo model")
    scores = evaluate(practice_questions(), demo_context)
    print(f"   {summary(scores)}")
    problems = build_problems(scores)
    for problem in problems:
        print(f"   {problem}")
    if problems:
        failed.append("evaluation")
    if failed:
        print(f"BUILD FAILED: {', '.join(failed)}")
        return 1
    print("BUILD PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
