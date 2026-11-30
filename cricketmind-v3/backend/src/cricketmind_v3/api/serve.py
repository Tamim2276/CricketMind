"""The live app, on the real data and the local model. From backend/:
    uv run uvicorn cricketmind_v3.api.serve:app --port 8000
Then open http://localhost:8000/docs. It refuses to start before the exam is locked: no
real answers before the lock (D-070)."""

from cricketmind_v3.api.main import create_app
from cricketmind_v3.pipeline.lock_exam import require_locked_exam

require_locked_exam()
app = create_app()
