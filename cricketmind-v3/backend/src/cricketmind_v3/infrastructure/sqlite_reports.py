"""Saved reports (Day 120): SQLite through SQLModel, one row per question asked. A row
keeps the whole answer as JSON, so a report reads back exactly as it was shown, receipts
and all, even after the engines change (their versions are in the receipts)."""

from pathlib import Path

from sqlalchemy.pool import StaticPool
from sqlmodel import Field, Session, SQLModel, create_engine, select


class ReportRow(SQLModel, table=True):
    __tablename__ = "reports"

    id: str = Field(primary_key=True)
    question: str
    status: str
    created: str = Field(index=True)  # ISO 8601: sorts in time order
    body: str  # the whole answer, as the API sent it (JSON)


class ReportStore:
    def __init__(self, path: Path | str) -> None:
        if str(path) == ":memory:":
            # one connection shared by every thread, for tests
            self.engine = create_engine(
                "sqlite://",
                connect_args={"check_same_thread": False},
                poolclass=StaticPool,
            )
        else:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.engine = create_engine(
                f"sqlite:///{path}", connect_args={"check_same_thread": False}
            )
        SQLModel.metadata.create_all(self.engine)

    def save(self, report_id: str, question: str, status: str, created: str, body: str):
        """Saved again as the question goes on: the last save is the one kept."""
        with Session(self.engine) as session:
            session.merge(
                ReportRow(
                    id=report_id,
                    question=question,
                    status=status,
                    created=created,
                    body=body,
                )
            )
            session.commit()

    def get(self, report_id: str) -> ReportRow | None:
        with Session(self.engine) as session:
            return session.get(ReportRow, report_id)

    def recent(self, limit: int = 20) -> list[ReportRow]:
        with Session(self.engine) as session:
            asked = select(ReportRow).order_by(ReportRow.created.desc()).limit(limit)
            return list(session.exec(asked).all())
