"""以核实过的交易日生成自选日报，并在本地服务运行时检查收盘提醒。"""

from datetime import datetime, time, timedelta
import logging
from math import isclose, isfinite
from threading import Lock, Thread
from time import sleep

import numpy as np

from memory.store import MemoryStoreError
from memory.watchlists import WatchlistStore, watchlist_path
from tools.market_hotspots import BEIJING, completed_dates
from tools.stock_data import StockDataError, get_stock_history


AUTO_AFTER = time(15, 30)
CHECK_SECONDS = 15 * 60
_GENERATION_LOCK = Lock()
_WORKER_LOCK = Lock()
_workers = {}


def closing_metrics(symbol, dates):
    day = dates[-1]
    start = dates[-22] if len(dates) >= 22 else day - timedelta(days=65)
    history = get_stock_history(symbol, start.isoformat(), day.isoformat())
    closes = dict(zip(history["date"].dt.date, history["close"]))
    if day not in closes:
        return {"status": "缺少当日收盘价"}

    close = float(closes[day])
    previous = closes.get(dates[-2]) if len(dates) > 1 else None
    change = (close / previous - 1) * 100 if previous is not None else None
    if change is not None and not isfinite(change):
        change = None

    def historical_volatility(window):
        if len(window) < 21 or not all(date in closes for date in window):
            return None
        prices = [closes[date] for date in window]
        return float(np.std(np.diff(np.log(prices)) * 100, ddof=1))

    current_volatility = historical_volatility(dates[-21:])
    prior_volatility = historical_volatility(dates[-22:-1])
    delta = None if current_volatility is None or prior_volatility is None else current_volatility - prior_volatility
    return {"status": "已核对", "close": close, "change": change, "volatility": current_volatility,
            "volatility_delta": delta, "source": history.attrs.get("source", "AKShare")}


def matching_alerts(rows, rules):
    values = {row["symbol"]: row for row in rows}
    alerts = []
    for rule in rules:
        row = values.get(rule["symbol"], {})
        kind, threshold = rule["kind"], rule["threshold"]
        value = row.get({"close_above": "close", "close_below": "close", "daily_move": "change",
                         "volatility": "volatility"}[kind])
        if kind == "daily_move" and value is not None:
            value = abs(value)
        if value is None:
            continue
        crossed = value <= threshold if kind == "close_below" else value >= threshold
        if crossed or isclose(value, threshold, rel_tol=1e-12, abs_tol=1e-12):
            alerts.append({**rule, "name": row["name"], "value": value})
    return alerts


def generate_dailies(store, group_ids, dates, now):
    """同一交易日内复用跨组行情，对已有日报保持幂等。"""
    if not dates:
        return {}
    if not _GENERATION_LOCK.acquire(blocking=False):
        raise RuntimeError("已有日报正在生成，请稍后查看。")
    try:
        day = dates[-1].isoformat()
        reports, by_symbol = {}, {}
        for group_id in group_ids:
            if saved := store.read_daily(group_id, day):
                reports[group_id] = saved
                continue
            rows = []
            for symbol, name in store.members(group_id).items():
                if symbol not in by_symbol:
                    try:
                        by_symbol[symbol] = closing_metrics(symbol, dates)
                    except StockDataError:
                        by_symbol[symbol] = {"status": "日线暂不可用"}
                rows.append({"symbol": symbol, "name": name, **by_symbol[symbol]})
            if any(row["status"] == "已核对" for row in rows):
                report = {"date": day, "generated_at": now.isoformat(timespec="seconds"), "rows": rows,
                          "alerts": matching_alerts(rows, store.alerts(group_id))}
                store.save_daily(group_id, day, report)
                reports[group_id] = store.read_daily(group_id, day)
        return reports
    finally:
        _GENERATION_LOCK.release()


def check_due(store, now):
    if now.weekday() >= 5 or now.time() < AUTO_AFTER:
        return
    today = now.date().isoformat()
    groups = [group for group in store.automatic_groups() if today not in store.daily_dates(group) and store.members(group)]
    if groups:
        dates = completed_dates(now)
        if dates and dates[-1] == now.date():
            generate_dailies(store, groups, dates, now)


def _worker(store):
    while True:
        try:
            check_due(store, datetime.now(BEIJING))
        except Exception:
            logging.getLogger(__name__).warning("本轮自选日报自动检查未完成。")
        sleep(CHECK_SECONDS)


def ensure_worker(store=None):
    path = store.path if store else watchlist_path()
    if not path.is_file():
        return
    with _WORKER_LOCK:
        if path in _workers and _workers[path].is_alive():
            return
        try:
            store = store or WatchlistStore(path)
            if not store.automatic_groups():
                return
        except MemoryStoreError:
            return
        thread = Thread(target=_worker, args=(store,), name="stockpilot-watchlist-daily", daemon=True)
        thread.start()
        _workers[path] = thread
