"""管理自选股、查看行情并开展批量研究。"""

from pathlib import Path

import pandas as pd
import streamlit as st

from forecasting.data import MIN_PRICES, ForecastDataError
from forecasting.models import GarchVariance, RollingVariance
from memory import MemoryStoreError
from memory.watchlists import WatchlistStore
from tools.watchlist_daily import ensure_worker
from ui import forecast_service, service
from ui.forecast_view import show_results
from ui.watchlist_daily import show_alert_banner, show_daily
from ui.watchlist_research import member_rows, show_briefs, show_quotes


_MODELS = {RollingVariance.name: "历史法", GarchVariance.name: "GARCH"}
_PROVIDERS = {"tencent": "腾讯证券", "eastmoney": "东方财富"}


def run_batch(symbols, results, *, prefer_saved, provider):
    start, end = forecast_service.default_range()
    saved = {}
    if prefer_saved:
        for _, snapshot in forecast_service.snapshots()[0]:
            metadata = snapshot["body"]["metadata"]
            symbol = metadata["symbol"]
            latest = metadata["actual_range"][-1]
            if (symbol not in symbols or metadata["data_kind"] != "live"
                    or metadata["record_count"] < MIN_PRICES or latest > end.isoformat()):
                continue
            current = saved.get(symbol)
            rank = (latest, metadata["fetched_at"])
            if current is None or rank > current[0]:
                saved[symbol] = (rank, snapshot)

    progress = st.progress(0)
    for index, symbol in enumerate(symbols):
        progress.progress(index / len(symbols), text=f"正在处理 {symbol} · {index + 1}/{len(symbols)}")
        try:
            if symbol in saved:
                snapshot = saved[symbol][1]
            else:
                snapshot = forecast_service.acquire(st.session_state, symbol, start.isoformat(), end.isoformat(),
                                                    provider, refresh=not prefer_saved)
            bundle, _ = forecast_service.run_snapshot(st.session_state, snapshot)
            results[symbol] = {"experiment": bundle["experiment"], "saved": symbol in saved}
        except ForecastDataError as exc:
            results[symbol] = {"error": service.public_text(exc)}
        except Exception:
            results[symbol] = {"error": "计算或保存失败，请核对本机环境后重试。"}
    progress.empty()


def show_comparison(results, members, group_id):
    rows = []
    for symbol, result in results.items():
        row = {"代码": symbol, "名称": members[symbol], "行情截止日": None, "状态": "未完成", "共同检验日": None}
        if experiment := result.get("experiment"):
            test = experiment["summary"]["test"]
            row["行情截止日"] = experiment["data_metadata"]["actual_range"][-1]
            row["共同检验日"] = test["paired_count"]
            predictions = experiment["next_observation"]["predictions"]
            available = sum(model["status"] == "ok" for model in predictions.values())
            row["状态"] = ("已完成" if available == len(_MODELS) else "部分模型有结果" if available else "预测失败")
            if result["saved"]:
                row["状态"] += " · 本地行情"
        for model, label in _MODELS.items():
            prediction = predictions[model] if experiment else {}
            error = test["models"][model]["paired_metrics"] if experiment else None
            row[f"{label}预测（%）"] = prediction.get("stddev") if prediction.get("status") == "ok" else None
            row[f"{label} QLIKE"] = error["qlike"] if error else None
        rows.append(row)

    comparison = pd.DataFrame(rows)
    numeric = ["共同检验日", *(f"{label}{suffix}" for label in _MODELS.values() for suffix in ("预测（%）", " QLIKE"))]
    comparison[numeric] = comparison[numeric].astype(float)
    columns = {key: st.column_config.NumberColumn(format="%.2f") for key in numeric if key != "共同检验日"}
    columns["共同检验日"] = st.column_config.NumberColumn(format="%.0f")
    columns["状态"] = st.column_config.TextColumn(help="本地行情可能是旧快照，请以行情截止日为准。")
    st.subheader("预测对比")
    st.dataframe(comparison, hide_index=True, width="stretch", column_config=columns)
    st.caption("QLIKE 是历史检验误差。同一股票、同一组检验日期内，数值越低越好。")

    symbol = st.selectbox("查看单股详情", list(results), index=None, key=f"watchlist_detail_{group_id}",
                         format_func=lambda code: f"{code} {members[code]}".strip())
    if symbol is not None:
        result = results[symbol]
        if "error" in result:
            st.warning(result["error"])
        else:
            show_results(result["experiment"])


def show_forecasts(members, group_id):
    if not members:
        st.info("没有符合筛选条件的股票。")
        return
    with st.form(f"forecast_watchlist_{group_id}"):
        symbols = st.multiselect("本次预测的股票", list(members), default=list(members),
                                 format_func=lambda code: f"{code} {members[code]}".strip())
        prefer_saved = st.checkbox("优先使用已保存行情", value=True,
                                   help="已保存行情可能较旧。取消勾选可为所选股票重新获取行情。")
        provider = st.selectbox("联网行情源", list(_PROVIDERS), format_func=_PROVIDERS.__getitem__)
        run = st.form_submit_button("开始批量预测", type="primary")
    batches = st.session_state.setdefault("watchlist_forecasts", {})
    if run:
        if not symbols:
            st.warning("请至少选择一只股票。")
        else:
            batches[group_id] = {}
            run_batch(symbols, batches[group_id], prefer_saved=prefer_saved, provider=provider)
    results = {code: result for code, result in batches.get(group_id, {}).items() if code in members}
    if results:
        show_comparison(results, members, group_id)


def show_groups(store):
    groups = store.groups()
    st.subheader("自选分组", anchor=False)
    with (st.expander("新建分组") if groups else st.container()):
        with st.form("create_watchlist", clear_on_submit=True, border=False):
            name = st.text_input("分组名称", value="" if groups else "长期观察", max_chars=40,
                                 placeholder="输入分组名称")
            if st.form_submit_button("创建分组", type="primary", width="stretch"):
                try:
                    st.session_state["watchlist_group"] = store.create(name)
                    st.rerun()
                except ValueError as exc:
                    st.warning(str(exc))
    if not groups:
        return None, "研究工作区", {}

    group_id = st.selectbox("当前分组", list(groups), format_func=groups.__getitem__, key="watchlist_group")
    with st.form(f"add_watchlist_{group_id}", clear_on_submit=True, enter_to_submit=True, border=False):
        with st.container(key="watchlist-stock-search"):
            field, action = st.columns([4, 1], gap="small", vertical_alignment="bottom")
            query = field.text_input("股票代码或简称", max_chars=60, placeholder="000001 或 平安银行")
            add_stock = action.form_submit_button("添加股票", icon=":material/search:", width="stretch",
                                                  help="搜索并添加到当前分组")
        if add_stock:
            try:
                symbol, name = service.resolve_stock(st.session_state, query)
                name = name or service.stock_display_name(st.session_state, symbol)
                if not store.add(group_id, symbol, name):
                    st.caption("这只股票已在当前分组。")
            except ValueError as exc:
                st.warning(service.public_text(exc))
    members = store.members(group_id)
    if members:
        with st.expander("移除股票"):
            with st.form(f"remove_watchlist_{group_id}", border=False):
                selected = st.selectbox("选择要移除的股票", list(members), index=None,
                                        format_func=lambda code: f"{code} {members[code]}".strip())
                if st.form_submit_button("从当前分组移除") and selected is not None:
                    store.remove(group_id, selected)
                    st.rerun()
    return group_id, groups[group_id], members


def show_empty(title, hint):
    st.html(f"""
        <div class="research-empty">
            <div class="research-empty-icon" aria-hidden="true"><span></span><span></span><span></span></div>
            <h3>{title}</h3>
            <p>{hint}</p>
        </div>
    """)


def show_workspace(store, group_id, title, members):
    st.subheader(f"{title} · {len(members)} 只股票" if group_id is not None else title, anchor=False)
    if group_id is not None:
        show_alert_banner(store, group_id)
    rows = member_rows(members, group_id)
    visible_members = dict(zip(rows["代码"], rows["名称"])) if members else {}
    quotes, briefs, forecasts, digest = st.tabs(["行情", "批量简报", "波动预测", "日报与提醒"])
    hint = "创建第一个分组，再添加股票。" if group_id is None else "输入股票代码或简称，添加到当前分组。"
    with quotes:
        if members:
            show_quotes(rows)
        else:
            show_empty("还没有自选股", hint)
    with briefs:
        if members:
            show_briefs(visible_members, group_id)
        else:
            show_empty("暂无可生成简报的股票", hint)
    with forecasts:
        if members:
            show_forecasts(visible_members, group_id)
        else:
            show_empty("暂无可预测的股票", hint)
    with digest:
        if group_id is not None and (members or store.daily_dates(group_id)):
            show_daily(store, group_id, members)
        else:
            show_empty("暂无收盘日报", hint)


def render():
    st.set_page_config(page_title="StockPilot · 自选研究", layout="wide")
    st.html(Path(__file__).resolve().parents[1] / "ui" / "watchlist.css")
    with st.container(key="research-hero"):
        heading, back = st.columns([3, 1], vertical_alignment="center")
        heading.title("自选研究", anchor=False)
        back.page_link("streamlit_app.py", label="返回首页", icon=":material/arrow_back:", width="stretch")

    store = WatchlistStore()
    ensure_worker(store)
    with st.container(key="research-layout"):
        settings, research = st.columns([1, 2.6], gap="medium")
        with settings.container(key="research-groups"):
            group_id, title, members = show_groups(store)
        with research.container(key="research-workspace"):
            show_workspace(store, group_id, title, members)


try:
    render()
except MemoryStoreError as exc:
    st.error(str(exc))
