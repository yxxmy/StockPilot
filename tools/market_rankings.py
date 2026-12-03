"""市场热点榜单的后台刷新和本机快照缓存。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, datetime
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3

import pandas as pd

from memory.store import DEFAULT_DB_PATH
from tools import market_hotspots as market


_REFRESH_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="market-ranking")


def _cache_path():
    return Path(os.environ.get("STOCKPILOT_DB_PATH", DEFAULT_DB_PATH)).expanduser().resolve().with_name("market_rankings.sqlite3")


def load_rankings():
    """读取每个榜单上次成功的快照，损坏记录独立跳过。"""
    path = _cache_path()
    if not path.exists():
        return {}, False
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            rows = db.execute("SELECT board, payload FROM market_rankings").fetchall()
    except (OSError, sqlite3.Error):
        return {}, True

    snapshots, damaged = {}, False
    for label, payload in rows:
        try:
            entry = json.loads(payload)
            quotes = pd.read_json(StringIO(entry["quotes"]), orient="split", dtype=False, convert_dates=False)
            required = {"代码", "名称", market.DAILY_RETURN} if label == "个股" else {"行业", market.DAILY_RETURN, market.DAILY_AMOUNT}
            if label == market.HISTORICAL_INDUSTRY:
                required = {"行业", *market.PERIOD_RETURNS.values(), *market.PERIOD_AMOUNTS.values()}
            fetched_at = datetime.fromisoformat(entry["fetched_at"])
            if (label not in {"个股", "行业", market.HISTORICAL_INDUSTRY} or quotes.empty
                    or not required <= set(quotes) or fetched_at.tzinfo is None):
                raise ValueError("快照格式无效")
            entry.update(quotes=quotes, fetched_at=fetched_at.astimezone(market.BEIJING),
                         reference_date=date.fromisoformat(entry["reference_date"]) if entry["reference_date"] else None)
            if label == market.HISTORICAL_INDUSTRY:
                entry["dates"] = [date.fromisoformat(day) for day in entry["dates"]]
            if not isinstance(entry["source"], str) or not entry["source"]:
                raise ValueError("快照缺少数据来源")
            snapshots[label] = entry
        except (KeyError, TypeError, ValueError, OverflowError):
            damaged = True
    return snapshots, damaged


def _save_ranking(path, label, snapshot, started_at):
    entry = {
        "quotes": snapshot["quotes"].to_json(orient="split", force_ascii=False, double_precision=15),
        "fetched_at": snapshot["fetched_at"].isoformat(),
        "reference_date": snapshot["reference_date"].isoformat() if snapshot["reference_date"] else None,
        "source": snapshot["source"],
    }
    if label == market.HISTORICAL_INDUSTRY:
        entry["dates"] = [day.isoformat() for day in snapshot["dates"]]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=3)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS market_rankings (
                    board TEXT PRIMARY KEY, started_at TEXT NOT NULL, payload TEXT NOT NULL
                )
            """)
            db.execute("""
                INSERT INTO market_rankings VALUES (?, ?, ?)
                ON CONFLICT(board) DO UPDATE SET started_at = excluded.started_at, payload = excluded.payload
                WHERE excluded.started_at >= market_rankings.started_at
            """, (label, started_at.isoformat(timespec="microseconds"), json.dumps(entry, ensure_ascii=False)))
        return True
    except (OSError, sqlite3.Error):
        return False


def _reference_dates(now, multi_day):
    try:
        if multi_day:
            return market.completed_dates(now)
        reference = market.latest_closed_date(now)
        return [reference] if reference else []
    except Exception:
        return []


def _refresh_ranking(path, label, source, started_at, calendar):
    if label == market.HISTORICAL_INDUSTRY:
        dates = calendar.result()
        quotes = market.industry_period_quotes(dates)
        fetched_at = datetime.now(market.BEIJING)
    else:
        quotes = market.stock_quotes() if label == "个股" else market.industry_quotes()
        fetched_at = datetime.now(market.BEIJING)
        try:
            dates = calendar.result(timeout=0.5)
        except TimeoutError:
            dates = []
    snapshot = {"quotes": quotes, "fetched_at": fetched_at,
                "reference_date": dates[-1] if dates else None, "source": source}
    if label == market.HISTORICAL_INDUSTRY:
        snapshot["dates"] = dates[-21:]
    return snapshot, _save_ranking(path, label, snapshot, started_at)


def start_rankings_refresh(*, multi_day=False):
    """同时刷新两个榜单，各自在抓取完成后单独保存。"""
    path = _cache_path()
    now = datetime.now(market.BEIJING)
    calendar = _REFRESH_POOL.submit(_reference_dates, now, multi_day)
    industry = market.HISTORICAL_INDUSTRY if multi_day else "行业"
    return {label: _REFRESH_POOL.submit(_refresh_ranking, path, label, source, now, calendar)
            for label, source in (("个股", market.STOCK_SOURCE), (industry, market.INDUSTRY_SOURCE))}
