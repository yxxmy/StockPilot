"""关注池与成分股的本地存储。"""

from contextlib import contextmanager
import json
from math import isfinite
import os
from pathlib import Path
import sqlite3
from unicodedata import normalize

from memory.store import DEFAULT_DB_PATH, MemoryStoreError, _symbol


RULE_LABELS = {
    "close_above": "收盘价 ≥（元）", "close_below": "收盘价 ≤（元）",
    "daily_move": "单日涨跌幅绝对值 ≥（%）", "volatility": "20 日历史波动 ≥（%）",
}


def watchlist_path():
    return Path(os.environ.get("STOCKPILOT_DB_PATH", DEFAULT_DB_PATH)).expanduser().resolve().with_name("watchlists.sqlite3")


class WatchlistStore:
    def __init__(self, path=None):
        self.path = watchlist_path() if path is None else path
        with self._connection() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS watchlists (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE COLLATE NOCASE
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS watchlist_stocks (
                    watchlist_id INTEGER NOT NULL REFERENCES watchlists(id) ON DELETE CASCADE,
                    symbol TEXT NOT NULL,
                    name TEXT NOT NULL,
                    PRIMARY KEY (watchlist_id, symbol)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS watchlist_schedule (
                    watchlist_id INTEGER PRIMARY KEY REFERENCES watchlists(id) ON DELETE CASCADE
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS watchlist_alerts (
                    watchlist_id INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    threshold REAL NOT NULL CHECK(threshold > 0),
                    PRIMARY KEY (watchlist_id, symbol, kind),
                    FOREIGN KEY (watchlist_id, symbol)
                        REFERENCES watchlist_stocks(watchlist_id, symbol) ON DELETE CASCADE
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS watchlist_dailies (
                    watchlist_id INTEGER NOT NULL REFERENCES watchlists(id) ON DELETE CASCADE,
                    trading_day TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    PRIMARY KEY (watchlist_id, trading_day)
                )
            """)

    @contextmanager
    def _connection(self):
        connection = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path, timeout=5)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        except (sqlite3.Error, OSError):
            raise MemoryStoreError("无法读写自选研究数据，请检查本机数据库和目录权限。") from None
        finally:
            if connection is not None:
                connection.close()

    def groups(self):
        with self._connection() as db:
            return {row["id"]: row["name"] for row in db.execute("SELECT id, name FROM watchlists ORDER BY id")}

    def create(self, name, *, initial_stock=None):
        name = normalize("NFKC", name).strip()
        if not 1 <= len(name) <= 40:
            raise ValueError("分组名称须为 1 到 40 个字符。")
        with self._connection() as db:
            cursor = db.execute("INSERT INTO watchlists(name) VALUES (?) ON CONFLICT(name) DO NOTHING", (name,))
            if not cursor.rowcount:
                raise ValueError("已有同名分组。")
            group_id = cursor.lastrowid
            if initial_stock is not None:
                self._save_member(db, group_id, *initial_stock)
            return group_id

    def members(self, group_id):
        with self._connection() as db:
            rows = db.execute("SELECT symbol, name FROM watchlist_stocks WHERE watchlist_id = ? ORDER BY symbol", (group_id,))
            return {row["symbol"]: row["name"] for row in rows}

    def add(self, group_id, symbol, name):
        with self._connection() as db:
            return self._save_member(db, group_id, symbol, name)

    @staticmethod
    def _save_member(db, group_id, symbol, name):
        cursor = db.execute("""
            INSERT INTO watchlist_stocks(watchlist_id, symbol, name) VALUES (?, ?, ?)
            ON CONFLICT(watchlist_id, symbol) DO UPDATE SET name = excluded.name
            WHERE excluded.name <> '' AND watchlist_stocks.name <> excluded.name
        """, (group_id, _symbol(symbol), name))
        return bool(cursor.rowcount)

    def remove(self, group_id, symbol):
        with self._connection() as db:
            db.execute("DELETE FROM watchlist_stocks WHERE watchlist_id = ? AND symbol = ?", (group_id, _symbol(symbol)))

    def automatic_groups(self):
        with self._connection() as db:
            return {row[0] for row in db.execute("SELECT watchlist_id FROM watchlist_schedule")}

    def set_automatic(self, group_id, enabled):
        with self._connection() as db:
            if enabled:
                db.execute("INSERT INTO watchlist_schedule VALUES (?) ON CONFLICT DO NOTHING", (group_id,))
            else:
                db.execute("DELETE FROM watchlist_schedule WHERE watchlist_id = ?", (group_id,))

    def alerts(self, group_id):
        with self._connection() as db:
            return [dict(row) for row in db.execute("""
                SELECT symbol, kind, threshold FROM watchlist_alerts
                WHERE watchlist_id = ? ORDER BY symbol, kind
            """, (group_id,))]

    def set_alert(self, group_id, symbol, kind, threshold):
        if kind not in RULE_LABELS or not isfinite(threshold) or threshold <= 0:
            raise ValueError("请填写大于 0 的有效提醒阈值。")
        with self._connection() as db:
            db.execute("""
                INSERT INTO watchlist_alerts VALUES (?, ?, ?, ?)
                ON CONFLICT(watchlist_id, symbol, kind) DO UPDATE SET threshold = excluded.threshold
            """, (group_id, _symbol(symbol), kind, threshold))

    def remove_alert(self, group_id, symbol, kind):
        with self._connection() as db:
            db.execute("DELETE FROM watchlist_alerts WHERE watchlist_id = ? AND symbol = ? AND kind = ?",
                       (group_id, _symbol(symbol), kind))

    def daily_dates(self, group_id):
        with self._connection() as db:
            return [row[0] for row in db.execute("""
                SELECT trading_day FROM watchlist_dailies WHERE watchlist_id = ? ORDER BY trading_day DESC
            """, (group_id,))]

    def read_daily(self, group_id, day):
        with self._connection() as db:
            row = db.execute("SELECT report_json FROM watchlist_dailies WHERE watchlist_id = ? AND trading_day = ?",
                             (group_id, day)).fetchone()
        if row:
            try:
                return json.loads(row[0])
            except ValueError:
                raise MemoryStoreError("无法读取该次自选日报。") from None
        return None

    def save_daily(self, group_id, day, report):
        with self._connection() as db:
            db.execute("""
                INSERT INTO watchlist_dailies VALUES (?, ?, ?) ON CONFLICT DO NOTHING
            """, (group_id, day, json.dumps(report, ensure_ascii=False, allow_nan=False)))
