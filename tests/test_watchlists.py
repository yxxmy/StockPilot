"""关注池持久化、离线目录和批量预测的页面集成。"""

from pathlib import Path
from datetime import date
from functools import partial
from unittest.mock import Mock

import arch  # noqa: F401；Windows 主线程先加载统计依赖。
import pandas as pd
import requests
from streamlit.testing.v1 import AppTest

from agents import workflow
from forecasting.data import ForecastDataError, create_snapshot
from memory import ReportStore
from memory.watchlists import WatchlistStore
from tools import watchlist_data
from tools.stock_data import EmptyDataError
from ui import forecast_service, service
from test_forecasting_data import frames  # noqa: F401


def _page():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"), default_timeout=60)
    return app.switch_page("pages/4_自选研究.py").run()


def _click(app, label):
    return next(button for button in app.button if button.label == label).click().run()


def _tencent_row(code, price, change, volume, *, symbol=None):
    fields = [""] * 37
    fields[2] = code[2:] if symbol is None else symbol
    fields[3], fields[32], fields[36] = price, change, volume
    return f'v_{code}="{"~".join(fields)}";'


def _eastmoney_company(code, industry):
    return {"SECUCODE": f"{code[2:]}.{code[:2]}", "SECURITY_CODE": code[2:], "EM2016": industry}


def test_empty_workspace_shows_tools_and_a_real_default_group_name():
    at = _page()
    assert not at.exception and not at.warning
    assert at.text_input[0].value == "长期观察"
    assert [tab.label for tab in at.tabs] == ["行情", "批量简报", "波动预测", "日报与提醒"]
    assert "创建第一个分组" in at.tabs[0].get("html")[0].proto.body
    _click(at, "创建分组")
    assert not at.exception and not at.warning
    assert list(WatchlistStore().groups().values()) == ["长期观察"]
    assert len(at.tabs) == 4
    assert "添加到当前分组" in at.tabs[0].get("html")[0].proto.body


def test_watchlist_forms_and_restart_with_offline_directory(monkeypatch):
    at = _page()
    at.text_input[0].set_value("长期观察")
    _click(at, "创建分组")
    at.text_input[1].set_value("平安银行")
    _click(at, "添加股票")
    assert not at.exception

    monkeypatch.setattr(service, "load_a_share_names", Mock(side_effect=ValueError("网络不可用")))
    fresh = _page()
    assert fresh.dataframe[0].value["代码"].tolist() == ["000001"]
    fresh.text_input[1].set_value("贵州茅台")
    _click(fresh, "添加股票")
    assert not fresh.exception
    assert fresh.dataframe[0].value["名称"].tolist() == ["平安银行", "贵州茅台"]
    _click(fresh, "添加股票")
    assert len(fresh.dataframe[0].value) == 2

    fresh.text_input[0].set_value("短期观察")
    _click(fresh, "创建分组")
    store = WatchlistStore()
    long_term, short_term = store.groups()
    assert fresh.selectbox(key="watchlist_group").value == short_term
    assert not store.members(short_term)
    fresh.selectbox(key="watchlist_group").select(long_term).run()
    remove = next(widget for widget in fresh.selectbox if widget.label == "选择要移除的股票")
    remove.select("000001")
    _click(fresh, "从当前分组移除")
    assert store.members(long_term) == {"600519": "贵州茅台"}


def test_batch_keeps_other_results_when_one_stock_fails(monkeypatch, tmp_path, frames):
    monkeypatch.setenv("STOCKPILOT_FORECAST_DIR", str(tmp_path))
    store = WatchlistStore()
    group = store.create("长期观察")
    for symbol, name in [("000001", "平安银行"), ("300750", "宁德时代"), ("600519", "贵州茅台")]:
        store.add(group, symbol, name)

    def snapshot(symbol, kind="live"):
        # 仅本测试将合成快照标为模拟线上来源，以覆盖缓存选择逻辑。
        return create_snapshot(*frames, symbol=symbol, source="tencent", start_date="20210101", end_date="20240101",
                               data_kind=kind)

    get_saved = Mock(return_value=([(None, snapshot("000001")), (None, snapshot("300750", "test_sample"))], 0))
    monkeypatch.setattr(forecast_service, "snapshots", get_saved)

    def acquire(_, symbol, *args, **kwargs):
        if symbol == "300750":
            raise ForecastDataError("测试：行情不足")
        return snapshot(symbol)

    fetch = Mock(side_effect=acquire)
    monkeypatch.setattr(forecast_service, "acquire", fetch)

    calculate = Mock(wraps=forecast_service.run_snapshot)
    monkeypatch.setattr(forecast_service, "run_snapshot", calculate)
    at = _page()
    get_saved.assert_not_called()
    calculate.assert_not_called()
    _click(at, "开始批量预测")
    assert not at.exception
    assert [call.args[1] for call in fetch.call_args_list] == ["300750", "600519"]
    assert calculate.call_count == 2
    result = at.tabs[2].dataframe[0].value.set_index("代码")
    assert result.loc["000001", "状态"].endswith(" · 本地行情")
    assert result.loc["300750", "状态"] == "未完成"
    assert result["历史法预测（%）"].dropna().gt(0).sum() == 2
    assert len(list((tmp_path / "experiments").iterdir())) == 2
    at.selectbox(key=f"watchlist_detail_{group}").select("000001").run()
    assert not at.exception and len(at.metric) == 2
    assert at.get("plotly_chart")
    at.selectbox(key=f"watchlist_detail_{group}").select("300750").run()
    assert at.warning[0].value == "测试：行情不足"
    assert calculate.call_count == 2


def test_quotes_filter_members_and_keep_timestamp_on_refresh_failure(monkeypatch):
    store = WatchlistStore()
    group = store.create("重点关注")
    store.add(group, "000001", "平安银行")
    store.add(group, "688256", "寒武纪")
    response = Mock(text="\n".join([
        _tencent_row("sz000001", "10.01", "-0.50", "1234"),
        _tencent_row("sh688256", "123.45", "1.25", "-"),
        _tencent_row("sh510000", "20", "0", "3"),
    ]))
    fetch = Mock(side_effect=[response, requests.ConnectionError("network unavailable")])
    profiles = {
        "SZ000001": _eastmoney_company("SZ000001", "金融-银行-股份制与城商行"),
        "SH688256": _eastmoney_company("SH600519", "食品饮料-饮料-白酒"),
    }

    def request(url, *, timeout, params=None):
        if url.startswith("https://qt.gtimg.cn/q="):
            return fetch(url)
        return Mock(json=Mock(return_value={"jbzl": [profiles[params["code"]]]}))

    download = Mock(side_effect=request)
    monkeypatch.setattr(watchlist_data.requests, "get", download)
    fallback = Mock(return_value=pd.DataFrame({"item": ["股票代码", "行业"], "value": ["600519", "不匹配"]}))
    monkeypatch.setattr(watchlist_data.ak, "stock_individual_info_em", fallback)

    at = _page()
    fetch.assert_called_once_with("https://qt.gtimg.cn/q=sz000001,sh688256")
    fallback.assert_called_once_with(symbol="688256")
    quotes = at.tabs[0].dataframe[0].value
    assert quotes["最新价（元）"].tolist() == [10.01, 123.45]
    assert quotes["涨跌幅（%）"].tolist() == [-0.50, 1.25]
    assert quotes["成交量（手）"].dropna().tolist() == [1234]
    assert quotes["板块"].tolist() == ["主板", "科创板"]
    assert quotes["行业"].tolist() == ["股份制与城商行", "未核实"]
    assert quotes["抓取时间"].notna().all()
    at.run()
    assert download.call_count == 3
    _click(at, "刷新行情")
    pd.testing.assert_frame_equal(at.tabs[0].dataframe[0].value, quotes)
    assert "本次更新 0/2" in at.warning[0].value

    _click(at, "加载行业")
    assert at.tabs[0].dataframe[0].value["行业"].tolist() == ["股份制与城商行", "未核实"]
    at.selectbox(key=f"watchlist_filter_板块_{group}").select("科创板").run()
    assert at.tabs[0].dataframe[0].value["代码"].tolist() == ["688256"]
    assert at.tabs[1].multiselect[0].value == ["688256"]
    assert at.tabs[2].multiselect[0].value == ["688256"]


def test_newly_added_stock_fetches_its_quote_and_industry_once(monkeypatch):
    store = WatchlistStore()
    group = store.create("观察")
    at = _page()
    client_get = requests.get

    def request(url, **options):
        if url == "https://qt.gtimg.cn/q=sh600519":
            return Mock(text=_tencent_row("sh600519", "1472.36", "0.23", "39808"))
        if options.get("params") == {"code": "SH600519"}:
            return Mock(json=Mock(return_value={"jbzl": [_eastmoney_company("SH600519", "食品饮料-饮料-白酒")]}))
        return client_get(url, **options)

    download = Mock(side_effect=request)
    monkeypatch.setattr(watchlist_data.requests, "get", download)
    at.text_input[1].set_value("贵州茅台")
    _click(at, "添加股票")
    row = at.tabs[0].dataframe[0].value.iloc[0]
    assert store.members(group) == {"600519": "贵州茅台"}
    assert row[["交易所", "板块", "行业", "最新价（元）", "涨跌幅（%）", "成交量（手）"]].tolist() == [
        "上交所", "主板", "白酒", 1472.36, 0.23, 39808,
    ]
    assert row["抓取时间"]
    assert download.call_count == 3
    at.run()
    assert download.call_count == 3


def test_batch_briefs_save_success_to_history_and_preserve_single_stock_state(monkeypatch):
    store = WatchlistStore()
    group = store.create("观察")
    store.add(group, "000001", "平安银行")
    store.add(group, "600519", "贵州茅台")
    prices = pd.DataFrame({"date": pd.date_range("2024-01-02", periods=30, freq="B"),
                           "open": 10.0, "high": 12.0, "low": 9.0, "close": 11.0, "volume": 100.0})

    def history(symbol, *_):
        if symbol == "000001":
            raise EmptyDataError("测试无数据")
        return prices

    load = Mock(side_effect=history)
    monkeypatch.setattr(workflow, "build_graph", partial(workflow.build_graph, history_loader=load))
    model = Mock(side_effect=AssertionError("批量简报不应调用模型"))
    monkeypatch.setattr(workflow, "DeepSeekClient", model)
    at = _page()
    at.session_state["result"] = {"symbol": "300750"}
    at.tabs[1].date_input[0].set_value(date(2024, 1, 1))
    at.tabs[1].date_input[1].set_value(date(2024, 3, 1))
    _click(at, "生成批量简报")
    assert not at.exception
    assert at.tabs[1].dataframe[0].value["状态"].tolist() == ["未完成", "已保存"]
    assert at.session_state["result"] == {"symbol": "300750"}
    assert [row["symbol"] for row in ReportStore().list_reports()] == ["600519"]
    at.selectbox(key=f"watchlist_brief_{group}").select("600519").run()
    assert at.tabs[1].get("plotly_chart") and at.tabs[1].get("download_button")
    at.selectbox(key=f"watchlist_brief_{group}").select("000001").run()
    assert at.tabs[1].warning
    assert load.call_count == 2
    model.assert_not_called()
