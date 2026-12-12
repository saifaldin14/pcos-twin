"""Background job runner with an SQLite job store.

Long analyses (lock-in scoring, intervention search, twin identification) run in a
single worker thread so that JAX compilation caches are shared and memory stays bounded
on small machines. Job state survives API restarts; results are stored as JSON.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


class JobStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, kind TEXT, status TEXT, "
                "created REAL, updated REAL, request TEXT, result TEXT, error TEXT)"
            )
            c.execute("UPDATE jobs SET status='failed', error='interrupted by restart' "
                      "WHERE status IN ('queued','running')")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, timeout=30)

    def create(self, kind: str, request: dict) -> str:
        jid = uuid.uuid4().hex[:12]
        now = time.time()
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?)",
                      (jid, kind, "queued", now, now, json.dumps(request), None, None))
        return jid

    def update(self, jid: str, status: str, result: Any = None, error: str | None = None) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE jobs SET status=?, updated=?, result=?, error=? WHERE id=?",
                      (status, time.time(), json.dumps(result) if result is not None else None, error, jid))

    def get(self, jid: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT id, kind, status, created, updated, request, result, error "
                            "FROM jobs WHERE id=?", (jid,)).fetchone()
        if row is None:
            return None
        return {
            "id": row[0], "kind": row[1], "status": row[2], "created": row[3], "updated": row[4],
            "request": json.loads(row[5]) if row[5] else None,
            "result": json.loads(row[6]) if row[6] else None,
            "error": row[7],
        }

    def recent(self, limit: int = 20) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT id, kind, status, created, updated FROM jobs "
                             "ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [{"id": r[0], "kind": r[1], "status": r[2], "created": r[3], "updated": r[4]} for r in rows]


class JobRunner:
    def __init__(self, store: JobStore, workers: int = 1):
        self.store = store
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="twin-job")

    def submit(self, kind: str, request: dict, fn: Callable[[], Any]) -> str:
        jid = self.store.create(kind, request)

        def run():
            self.store.update(jid, "running")
            try:
                self.store.update(jid, "done", result=fn())
            except Exception as exc:  # noqa: BLE001 - surfaced to the client as job error
                self.store.update(jid, "failed", error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}")

        self._pool.submit(run)
        return jid

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
