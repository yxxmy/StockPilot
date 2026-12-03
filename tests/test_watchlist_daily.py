"""自选日报的交易日、阈值、持久化和界面回归。"""

from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
from streamlit.testing.v1 import AppTest

from memory.watchlists import WatchlistStore
from tools import watchlist_daily as daily
from tools.stock_data import StockDataError


def price_history():
    dates = pd.bdate_range(end="2026-11-27", periods=23)
    closes = [10 + (index % 3) * 0.2 for index in range(len(dates) - 1)] + [8.0]
    frame = pd.DataFrame({"date": dates, "close": closes})
    frame.attrs["source"] = "测试行情"
    return list(dates.date), frame


def test_auto_waits_for_confirmed_close_and_reuses_quotes_across_groups(monkeypatch):
    dates, prices = price_history()
    market_dates = Mock(side_effect=[dates[:-1], dates])
    monkeypatch.setattr(daily, "completed_dates", market_dates)
    history = Mock(side_effect=lambda symbol, *args: prices if symbol == "000001" else prices.iloc[:-1])
    monkeypatch.setattr(daily, "get_stock_history", history)
    store = WatchlistStore()
    first, second = store.create("长期"), store.create("短期")
    store.add(first, "000001", "平安银行")
    store.add(first, "600519", "贵州茅台")
    store.add(second, "000001", "平安银行")
    for group in (first, second):
        store.set_automatic(group, True)
    store.set_alert(first, "000001", "close_below", 8.0)
    store.set_alert(first, "000001", "daily_move", 10.0)
    store.set_alert(first, "000001", "volatility", 1.0)
    store.set_alert(first, "600519", "close_above", 1.0)
    check = datetime(2026, 11, 27, 16, tzinfo=daily.BEIJING)
    daily.check_due(store, check.replace(hour=15, minute=29))
    daily.check_due(store, check + timedelta(days=1))
    market_dates.assert_not_called()
    daily.check_due(store, check)
    assert not store.daily_dates(first)
    daily.check_due(store, check)
    daily.check_due(store, check)
    assert market_dates.call_count == history.call_count == 2

    reopened = WatchlistStore()
    assert reopened.automatic_groups() == {first, second}
    assert reopened.daily_dates(first) == reopened.daily_dates(second) == ["2026-11-27"]
    report = reopened.read_daily(first, "2026-11-27")
    assert report["rows"][0]["change"] < 0
    assert report["rows"][0]["volatility_delta"] > 0
    assert report["rows"][1]["status"] == "缺少当日收盘价"
    assert [item["kind"] for item in report["alerts"]] == ["close_below", "daily_move", "volatility"]
    store.remove(first, "600519")
    assert len(store.alerts(first)) == 3
    assert len(store.read_daily(first, "2026-11-27")["rows"]) == 2


def test_auto_retries_when_no_daily_prices_were_available(monkeypatch):
    dates, prices = price_history()
    monkeypatch.setattr(daily, "completed_dates", Mock(return_value=dates))
    history = Mock(side_effect=[StockDataError("测试行情失败"), prices])
    monkeypatch.setattr(daily, "get_stock_history", history)
    store = WatchlistStore()
    group = store.create("观察")
    store.add(group, "000001", "平安银行")
    store.set_automatic(group, True)
    check = datetime(2026, 11, 27, 16, tzinfo=daily.BEIJING)
    daily.check_due(store, check)
    assert not store.daily_dates(group)
    daily.check_due(store, check)
    assert store.daily_dates(group) == ["2026-11-27"]


def test_alert_includes_exact_threshold_despite_roundoff():
    rows = [{"symbol": "000001", "name": "测试股票", "change": (9 / 10 - 1) * 100}]
    rules = [{"symbol": "000001", "kind": "daily_move", "threshold": 10.0}]
    assert len(daily.matching_alerts(rows, rules)) == 1


def test_renamed_page_saves_rule_enables_auto_and_displays_daily(monkeypatch):
    dates, prices = price_history()
    monkeypatch.setattr(daily, "ensure_worker", Mock())
    monkeypatch.setattr(daily, "completed_dates", Mock(return_value=dates))
    history = Mock(return_value=prices)
    monkeypatch.setattr(daily, "get_stock_history", history)
    store = WatchlistStore()
    group = store.create("长期观察")
    store.add(group, "000001", "平安银行")
    main = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    at = AppTest.from_file(str(main)).switch_page("pages/4_自选研究.py").run()
    assert not at.exception and at.title[0].value == "自选研究"
    digest = at.tabs[-1]
    digest.number_input[0].set_value(7.0)
    next(button for button in digest.button if button.label == "保存提醒条件").click().run()
    assert store.alerts(group)[0]["threshold"] == 7.0
    at.button(key=f"toggle_daily_{group}").click().run()
    assert store.automatic_groups() == {group}
    at.button(key=f"generate_daily_{group}").click().run()
    assert not at.exception
    assert at.tabs[-1].dataframe[0].value["收盘价（元）"].tolist() == [8.0]
    assert "触发的提醒" in [item.value for item in at.tabs[-1].subheader]
    at.button(key=f"generate_daily_{group}").click().run()
    assert not at.exception
    history.assert_called_once()
