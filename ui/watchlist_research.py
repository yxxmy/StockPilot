"""关注池行情、筛选与个股简报。"""

from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from agents.deepseek import AgentError
from tools.market_hotspots import BEIJING
from tools.watchlist_data import QUOTE_FIELDS, watchlist_industries, watchlist_quotes
from ui import service
from ui.report_view import show_report


def member_rows(members, group_id):
    seen = st.session_state.setdefault("watchlist_loaded_members", {})
    if not members:
        seen.pop(group_id, None)
        return pd.DataFrame()
    new_symbols = [symbol for symbol in members if symbol not in seen.get(group_id, ())]
    seen[group_id] = set(members)
    quotes = st.session_state.setdefault("watchlist_quotes", {})
    industries = st.session_state.setdefault("watchlist_industries", {})
    feedback = st.session_state.setdefault("watchlist_quote_feedback", {})
    refresh, classify = st.columns(2)
    manual_refresh = refresh.button("刷新行情", key=f"watchlist_refresh_{group_id}", width="stretch")
    manual_classify = classify.button("加载行业", key=f"watchlist_industries_{group_id}", width="stretch")
    quote_symbols = list(members) if manual_refresh else new_symbols
    industry_symbols = list(members) if manual_classify else [symbol for symbol in new_symbols if symbol not in industries]
    if quote_symbols:
        with st.spinner("正在读取腾讯证券行情…"):
            incoming = watchlist_quotes(quote_symbols)
        updated = sum(bool(quote["抓取时间"]) for quote in incoming.values())
        for symbol, quote in incoming.items():
            if quote["抓取时间"] or symbol not in quotes:
                quotes[symbol] = quote
        if manual_refresh:
            feedback[group_id] = "" if updated == len(members) else f"本次更新 {updated}/{len(members)} 只，未更新的股票保留上次可用行情。"
        elif updated < len(quote_symbols):
            st.caption("部分股票暂时未获取到行情，可点「刷新行情」重试。")
    if industry_symbols:
        with st.spinner("正在读取公司行业资料…"):
            verified = watchlist_industries(industry_symbols)
        industries.update(verified)
        if manual_classify and len(verified) < len(industry_symbols):
            st.caption(f"本次核实 {len(verified)}/{len(industry_symbols)} 只股票的行业。")
    if message := feedback.get(group_id):
        st.warning(message)

    rows = pd.DataFrame([
        {"代码": symbol, "名称": name, "交易所": quotes.get(symbol, {}).get("交易所"),
         "板块": quotes.get(symbol, {}).get("板块"), "行业": industries.get(symbol),
         **{field: quotes.get(symbol, {}).get(field) for field in (*QUOTE_FIELDS.values(), "抓取时间")}}
        for symbol, name in members.items()
    ])
    catalog = rows[["交易所", "板块", "行业"]].fillna("未核实")
    active = pd.Series(True, index=rows.index)
    filters = st.columns(3)
    for column, field in zip(filters, catalog.columns):
        values = sorted(set(catalog[field]) - {"未核实"})
        if values:
            if "未核实" in set(catalog[field]):
                values.append("未核实")
            chosen = column.selectbox(field, [None, *values], key=f"watchlist_filter_{field}_{group_id}",
                                      format_func=lambda value: "全部" if value is None else value)
            if chosen is not None:
                active &= catalog[field].eq(chosen)
    return rows.loc[active]


def show_quotes(rows):
    if rows.empty:
        st.info("没有符合筛选条件的股票。")
        return
    rows = rows.copy()
    has_industry = rows["行业"].notna().any()
    rows["行业"] = rows["行业"].fillna("未核实")
    numeric = list(QUOTE_FIELDS.values())
    rows[numeric] = rows[numeric].astype(float)
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        **{name: st.column_config.NumberColumn(format="%.2f") for name in numeric},
        "抓取时间": st.column_config.TextColumn(help="北京时间，表示系统取得行情的时间。"),
    })
    if rows["抓取时间"].notna().any():
        st.caption("腾讯证券 · 抓取时间为北京时间，休市时显示最近交易行情。")
    if has_industry:
        st.caption("行业来源 · 东方财富公司资料")


def _run_briefs(symbols, start, end, results):
    progress = st.progress(0)
    for index, symbol in enumerate(symbols):
        progress.progress(index / len(symbols), text=f"正在生成 {symbol} · {index + 1}/{len(symbols)}")
        try:
            result, _ = service.analyze_result(st.session_state, symbol, start.isoformat(), end.isoformat(), "本地规则")
            results[symbol] = {"report": result}
        except AgentError as exc:
            results[symbol] = {"error": (getattr(exc, "diagnostic", None) or {}).get("message", "分析未完成。")}
        except ValueError as exc:
            results[symbol] = {"error": service.public_text(exc)}
        except Exception:
            results[symbol] = {"error": "分析或保存失败。"}
    progress.empty()


def show_briefs(members, group_id):
    if not members:
        st.info("没有符合筛选条件的股票。")
        return
    today = datetime.now(BEIJING).date()
    with st.form(f"brief_watchlist_{group_id}"):
        symbols = st.multiselect("本次生成简报的股票", list(members), default=list(members),
                                 format_func=lambda code: f"{code} {members[code]}".strip())
        first, last = st.columns(2)
        start = first.date_input("简报开始日期", today - timedelta(days=365))
        end = last.date_input("简报结束日期", today)
        submitted = st.form_submit_button("生成批量简报", type="primary")
    batches = st.session_state.setdefault("watchlist_briefs", {})
    if submitted:
        if not symbols or start > end or (end - start).days > 3660:
            st.warning("请选择股票，并填写有效日期区间（最多 3660 天）。")
        else:
            batches[group_id] = {}
            _run_briefs(symbols, start, end, batches[group_id])
    results = {code: outcome for code, outcome in batches.get(group_id, {}).items() if code in members}
    if not results:
        return
    rows = []
    for code, outcome in results.items():
        result = outcome.get("report")
        market = result["market_facts"] if result else {}
        risk = result["risk_facts"] if result else {}
        drawdown = risk.get("max_drawdown_pct") if market.get("record_count", 0) > 1 else None
        rows.append({"代码": code, "名称": members[code], "行情截止日": market.get("actual_range", [None])[-1],
                     "收盘价（元）": market.get("latest", {}).get("close"), "区间涨跌幅（%）": risk.get("sample_return_pct") if drawdown is not None else None,
                     "最大回撤（%）": abs(drawdown) if drawdown is not None else None,
                     "状态": "已保存" if result else "未完成"})
    summary = pd.DataFrame(rows)
    numeric = ["收盘价（元）", "区间涨跌幅（%）", "最大回撤（%）"]
    summary[numeric] = summary[numeric].astype(float)
    st.dataframe(summary, hide_index=True, width="stretch", column_config={
        name: st.column_config.NumberColumn(format="%.2f") for name in numeric
    })
    code = st.selectbox("查看单股简报", list(results), index=None, key=f"watchlist_brief_{group_id}",
                        format_func=lambda symbol: f"{symbol} {members[symbol]}".strip())
    if code is not None:
        if result := results[code].get("report"):
            show_report(result["report"], scope=f"watchlist_{group_id}_{code}", result=result)
        else:
            st.warning(results[code]["error"])
