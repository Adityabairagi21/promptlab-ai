"""Experiment history in a local SQLite file."""
from __future__ import annotations

import csv
import io
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from promptlab.schemas import Experiment

COLUMNS = list(Experiment.model_fields)
_JSON = {"parameters", "ratings"}


class HistoryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        others = ", ".join(c for c in COLUMNS if c != "id")
        with closing(self._db()) as db, db:
            db.execute(f"CREATE TABLE IF NOT EXISTS experiments (id TEXT PRIMARY KEY, {others})")

    def _db(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def save(self, e: Experiment) -> None:
        row = [json.dumps(v, ensure_ascii=False) if k in _JSON else v for k, v in e.model_dump().items()]
        with closing(self._db()) as db, db:
            db.execute(f"INSERT OR REPLACE INTO experiments ({','.join(COLUMNS)}) "
                       f"VALUES ({','.join('?' * len(COLUMNS))})", row)

    def all(self) -> list[Experiment]:
        with closing(self._db()) as db:
            rows = db.execute(f"SELECT {','.join(COLUMNS)} FROM experiments "
                              "ORDER BY created_at DESC, rowid DESC").fetchall()
        return [Experiment(**{k: json.loads(v) if k in _JSON else v for k, v in zip(COLUMNS, r)}) for r in rows]

    def annotate(self, exp_id: str, observations: str | None = None, ratings: dict[str, int] | None = None) -> None:
        with closing(self._db()) as db, db:
            if observations is not None:
                db.execute("UPDATE experiments SET observations=? WHERE id=?", (observations.strip(), exp_id))
            if ratings is not None:
                db.execute("UPDATE experiments SET ratings=? WHERE id=?", (json.dumps(ratings), exp_id))

    def clear(self) -> None:
        with closing(self._db()) as db, db:
            db.execute("DELETE FROM experiments")


def _safe_cell(v):
    """Stop spreadsheet programs from running model output as a formula."""
    return "'" + v if isinstance(v, str) and v and v[0] in "=+-@\t\r" else v


def to_csv(experiments: list[Experiment]) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(COLUMNS)
    for e in experiments:
        w.writerow([json.dumps(v, ensure_ascii=False) if k in _JSON else _safe_cell(v)
                    for k, v in e.model_dump().items()])
    return buf.getvalue().encode("utf-8-sig")  # the BOM lets Excel show non-English text
