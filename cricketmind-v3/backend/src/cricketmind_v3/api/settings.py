"""The API's settings (Day 115): from the environment, or from backend/.env, which is never
committed (Day 124). Every value has a safe default, so the app starts without a file."""

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[3]
ROOT = BACKEND.parent
ENV_FILE = BACKEND / ".env"


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=value lines; a # starts a note. Quotes around a value are taken off."""
    found = {}
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        found[key.strip()] = value.strip().strip('"').strip("'")
    return found


@dataclass(frozen=True, kw_only=True)
class Settings:
    database: Path  # the DuckDB file, opened read-only
    model: str  # the Ollama model
    runs: Path  # where runs are saved after every step (SQLite)
    reports: Path  # the reports table (SQLite, Day 120)
    clips: Path  # uploaded clips (Day 121)
    max_clip_bytes: int  # the largest clip accepted
    origins: tuple[str, ...]  # the sites allowed to call the API (CORS, Day 124)
    # Phase 6A: the jobs that run on their own
    schedule: bool = False  # the scheduler runs beside the API only when this is on
    timezone: str = "Asia/Dhaka"  # the jobs' clock
    refresh_at: str = "06:00"  # the data refresh, every day at this time
    jobs: Path = ROOT / "data" / "jobs.db"  # the job log (Day 126)
    snapshots: Path = ROOT / "data" / "snapshots"  # every snapshot, one live (Day 127)
    player_meta: Path = ROOT / "data" / "raw" / "player_meta.csv"
    hand_labels: Path = ROOT / "data" / "hand_labels.csv"
    releases: Path = (
        ROOT / "data" / "releases"
    )  # the evaluation gate's record (Day 129)
    traces: Path = ROOT / "data" / "traces"  # one trace per question (Day 130)
    monitor: Path = ROOT / "data" / "monitor"  # the daily numbers and alerts (Day 131)
    watchlist: Path = ROOT / "data" / "watchlist.txt"  # saved questions (Day 132)
    briefs: Path = ROOT / "data" / "briefs"  # the checked briefs (Day 132)
    claims: Path = ROOT / "data" / "claims.db"  # saved reviews, watched (Day 134)
    dossiers: Path = ROOT / "data" / "dossiers"  # fixtures and their dossiers (Day 137)
    match_reports: Path = ROOT / "data" / "match_reports"  # one per match (Day 140)
    # the tipline (Day 141): the bot's token is a secret, only ever in backend/.env
    telegram_token: str = ""
    telegram_api: str = "https://api.telegram.org"
    public_url: str = "http://localhost:8000"  # where a reply's receipts link points
    tipline: Path = (
        ROOT / "data" / "tipline"
    )  # how far it got, and the cards it was sent
    # the competitions reported on after each refresh (Day 140)
    report_competitions: tuple[str, ...] = (
        "Bangladesh Premier League",
        "Indian Premier League",
    )


def load_settings(env_file: Path = ENV_FILE) -> Settings:
    """The environment wins over the file; the file wins over the defaults."""
    values = read_env_file(env_file)
    for key, value in os.environ.items():
        if key.startswith("CRICKETMIND_"):
            values[key] = value

    def get(key: str, default: str) -> str:
        return values.get(f"CRICKETMIND_{key}", default)

    origins = []
    for origin in get("ORIGINS", "http://localhost:5173").split(","):
        if origin.strip():
            origins.append(origin.strip())
    return Settings(
        database=Path(get("DATABASE", str(ROOT / "data" / "cricket.duckdb"))),
        model=get("MODEL", "qwen2.5:7b"),
        runs=Path(get("RUNS", str(ROOT / "data" / "api_runs.db"))),
        reports=Path(get("REPORTS", str(ROOT / "data" / "reports.db"))),
        clips=Path(get("CLIPS", str(ROOT / "data" / "clips"))),
        max_clip_bytes=int(get("MAX_CLIP_BYTES", str(50 * 1024 * 1024))),
        origins=tuple(origins),
        schedule=get("SCHEDULE", "off").lower() in ("on", "1", "true", "yes"),
        timezone=get("TIMEZONE", "Asia/Dhaka"),
        refresh_at=get("REFRESH_AT", "06:00"),
        jobs=Path(get("JOBS", str(ROOT / "data" / "jobs.db"))),
        snapshots=Path(get("SNAPSHOTS", str(ROOT / "data" / "snapshots"))),
        player_meta=Path(
            get("PLAYER_META", str(ROOT / "data" / "raw" / "player_meta.csv"))
        ),
        hand_labels=Path(get("HAND_LABELS", str(ROOT / "data" / "hand_labels.csv"))),
        releases=Path(get("RELEASES", str(ROOT / "data" / "releases"))),
        traces=Path(get("TRACES", str(ROOT / "data" / "traces"))),
        monitor=Path(get("MONITOR", str(ROOT / "data" / "monitor"))),
        watchlist=Path(get("WATCHLIST", str(ROOT / "data" / "watchlist.txt"))),
        briefs=Path(get("BRIEFS", str(ROOT / "data" / "briefs"))),
        claims=Path(get("CLAIMS", str(ROOT / "data" / "claims.db"))),
        dossiers=Path(get("DOSSIERS", str(ROOT / "data" / "dossiers"))),
        match_reports=Path(get("MATCH_REPORTS", str(ROOT / "data" / "match_reports"))),
        telegram_token=get("TELEGRAM_TOKEN", ""),
        telegram_api=get("TELEGRAM_API", "https://api.telegram.org"),
        public_url=get("PUBLIC_URL", "http://localhost:8000"),
        tipline=Path(get("TIPLINE", str(ROOT / "data" / "tipline"))),
        report_competitions=listed(
            get(
                "REPORT_COMPETITIONS", "Bangladesh Premier League,Indian Premier League"
            )
        ),
    )


def listed(text: str) -> tuple[str, ...]:
    found = []
    for part in text.split(","):
        if part.strip():
            found.append(part.strip())
    return tuple(found)
