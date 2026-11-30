"""The job log (Day 126): what ran on its own, when, and how it ended.

Run from backend/:
    uv run python scripts/jobs.py         the latest 30 runs
    uv run python scripts/jobs.py 100     the latest 100
"""

import sys

from cricketmind_v3.api.settings import load_settings
from cricketmind_v3.infrastructure.sqlite_job_log import SqliteJobLog


def main(arguments: list[str]) -> int:
    limit = 30
    if arguments:
        limit = int(arguments[0])
    settings = load_settings()
    if not settings.jobs.exists():
        print("no job has run yet")
        return 0
    for run in SqliteJobLog(settings.jobs).runs(limit):
        finished = run["finished"] or "(not finished)"
        print(
            f"{run['job']:8} {run['key']:14} {run['status']:8} "
            f"try {run['attempts']}  {run['started']} -> {finished}  {run['note']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
