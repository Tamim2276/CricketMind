"""Day 125: write the API's contract to docs/api/openapi.json, from the code. The website's
types are made from this file (Day 145). Run from backend/:
    uv run python scripts/export_openapi.py
It uses the fake mode, so it needs no database and no model."""

import json
from pathlib import Path

from cricketmind_v3.api.fake_mode import app

OUT = Path(__file__).resolve().parents[2] / "docs" / "api" / "openapi.json"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
