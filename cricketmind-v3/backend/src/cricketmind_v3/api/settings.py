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
    )
