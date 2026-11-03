"""Local SQLite run history. No connection strings, API keys or raw rows stored."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


class JobStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self.connect() as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, status TEXT, created REAL, request TEXT, result TEXT, error TEXT)"
            )
            con.execute(
                "CREATE TABLE IF NOT EXISTS events (job TEXT, sequence INTEGER, payload TEXT, PRIMARY KEY(job, sequence))"
            )
            con.execute(
                "UPDATE jobs SET status='interrupted', error='Server restarted; resubmit the request.' WHERE status IN ('queued', 'running')"
            )

    def connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def create(self, job_id: str, request: dict):
        with self.connect() as con:
            con.execute(
                "INSERT INTO jobs VALUES (?, 'queued', ?, ?, NULL, NULL)",
                (job_id, time.time(), json.dumps(request)),
            )

    def update(self, job_id: str, status: str, result=None, error=None):
        with self.connect() as con:
            con.execute(
                "UPDATE jobs SET status=?, result=?, error=? WHERE id=?",
                (status, json.dumps(result) if result is not None else None, error, job_id),
            )

    def event(self, job_id: str, event: dict):
        with self.connect() as con:
            con.execute(
                "INSERT INTO events VALUES (?, ?, ?)",
                (job_id, event["sequence"], json.dumps(event)),
            )

    def get(self, job_id: str) -> dict | None:
        with self.connect() as con:
            row = con.execute(
                "SELECT id, status, created, request, result, error FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            events = [
                json.loads(r[0])
                for r in con.execute(
                    "SELECT payload FROM events WHERE job=? ORDER BY sequence", (job_id,)
                )
            ]
        return {
            "id": row[0],
            "status": row[1],
            "created": row[2],
            "request": json.loads(row[3]),
            "result": json.loads(row[4]) if row[4] else None,
            "error": row[5],
            "events": events,
        }

    def recent(self) -> list[dict]:
        with self.connect() as con:
            rows = con.execute(
                "SELECT id, status, created, request FROM jobs ORDER BY created DESC LIMIT 30"
            ).fetchall()
        return [
            {"id": row[0], "status": row[1], "created": row[2], "request": json.loads(row[3])}
            for row in rows
        ]
