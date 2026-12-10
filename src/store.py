"""SQLite log of conversations. Phone numbers are stored only as a salted hash (LGPD-friendly)."""
import hashlib
import os
import sqlite3
from pathlib import Path

DEFAULT_DB = Path(os.environ.get("CHATBOT_DB", Path(__file__).resolve().parent.parent / "data" / "chat.db"))
SALT = os.environ.get("PHONE_SALT", "dev-salt")

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  wa_message_id TEXT UNIQUE,
  user_hash TEXT NOT NULL,
  role TEXT NOT NULL CHECK (role IN ('user', 'bot', 'human')),
  text TEXT NOT NULL,
  outcome TEXT,            -- answered | fallback | handoff (bot rows only)
  latency_ms INTEGER,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS handoffs (user_hash TEXT PRIMARY KEY, since TEXT NOT NULL DEFAULT (datetime('now')));
"""


def user_hash(phone: str) -> str:
    return hashlib.sha256((SALT + phone).encode()).hexdigest()[:16]


class Store:
    def __init__(self, path: Path | str = DEFAULT_DB):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.executescript(SCHEMA)

    def seen(self, wa_message_id: str | None) -> bool:
        return bool(wa_message_id) and self.con.execute(
            "SELECT 1 FROM messages WHERE wa_message_id = ?", (wa_message_id,)).fetchone() is not None

    def add(self, uh: str, role: str, text: str, outcome=None, latency_ms=None, wa_message_id=None) -> None:
        self.con.execute(
            "INSERT INTO messages (wa_message_id, user_hash, role, text, outcome, latency_ms) VALUES (?,?,?,?,?,?)",
            (wa_message_id, uh, role, text, outcome, latency_ms))
        self.con.commit()

    def history(self, uh: str, n: int = 4) -> list[tuple[str, str]]:
        rows = self.con.execute(
            "SELECT role, text FROM messages WHERE user_hash = ? ORDER BY id DESC LIMIT ?", (uh, n)).fetchall()
        return rows[::-1]

    def in_handoff(self, uh: str) -> bool:
        return self.con.execute("SELECT 1 FROM handoffs WHERE user_hash = ?", (uh,)).fetchone() is not None

    def start_handoff(self, uh: str) -> None:
        self.con.execute("INSERT OR IGNORE INTO handoffs (user_hash) VALUES (?)", (uh,))
        self.con.commit()

    def end_handoff(self, uh: str) -> None:
        self.con.execute("DELETE FROM handoffs WHERE user_hash = ?", (uh,))
        self.con.commit()

    def metrics(self) -> dict:
        q = lambda sql: self.con.execute(sql).fetchone()[0]
        bot = q("SELECT COUNT(*) FROM messages WHERE role = 'bot'")
        by = dict(self.con.execute("SELECT outcome, COUNT(*) FROM messages WHERE role = 'bot' GROUP BY outcome"))
        return {
            "conversations": q("SELECT COUNT(DISTINCT user_hash) FROM messages"),
            "user_messages": q("SELECT COUNT(*) FROM messages WHERE role = 'user'"),
            "bot_replies": bot,
            "answered": by.get("answered", 0),
            "fallback": by.get("fallback", 0),
            "handoff": by.get("handoff", 0),
            "containment_rate": round(by.get("answered", 0) / bot, 3) if bot else None,
            "avg_latency_ms": round(q("SELECT COALESCE(AVG(latency_ms), 0) FROM messages WHERE role = 'bot'")),
        }
