from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class SQLiteSession:
    def __init__(self, path: str | Path = ".agent/sessions.db"):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL, created_at REAL NOT NULL)""")
        self.db.commit()

    def append(self, session_id: str, message: dict[str, Any]) -> None:
        self.db.execute("INSERT INTO messages(session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                        (session_id, message["role"], json.dumps(message, ensure_ascii=False), time.time()))
        self.db.commit()

    def load(self, session_id: str) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT content FROM messages WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def close(self) -> None:
        self.db.close()
