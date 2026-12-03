"""StockPilot 市场热点页。"""

import plotly.graph_objects as go
import streamlit as st

from tools import market_hotspots, market_rankings


_RETURN = "涨跌幅（%）"
_AMOUNT = "成交额（亿元）"
_PERIODS = {1: "单日", 5: "近 5 个交易日", 20: "近 20 个交易日"}


def _caption(snapshot, *, cached):
    reference = snapshot["reference_date"]
    fetched = snapshot["fetched_at"].strftime("%Y-%m-%d %H:%M:%S")
    origin = "本地缓存 · " if cached else ""
    st.caption(f"{origin}{snapshot['source']} · 最近已收盘参考日 {reference or '无法获取'} · 抓取时间 {fetched}（北京时间）")


def _table(rows, **selection_options):
    return st.dataframe(
        rows, hide_index=True, width="stretch",
        column_config={
            label: st.column_config.NumberColumn(format="%.2f")
            for label in (
                _RETURN, _AMOUNT, "换手率（%）", "领涨股涨跌幅（%）",
                *market_hotspots.PERIOD_RETURNS.values(), *market_hotspots.PERIOD_AMOUNTS.values(),
            )
        },
        **selection_options,
    )


def _show_stocks(stock, days, *, cached):
    _caption(stock, cached=cached)
    st.caption("快照接口未提供所属交易日，行情日期未确认。盘中刷新可能返回未收盘行情。")
    order = market_hotspots.PERIOD_RETURNS.get(days, _RETURN)
    columns = ["代码", "名称", order] if days != 1 else ["代码", "名称", _RETURN, _AMOUNT, "换手率（%）"]
    quotes = stock["quotes"].reindex(columns=columns)
    available = quotes[order].count()
    st.caption(f"涨幅可用 {available:,} / {len(quotes):,} 只 A 股。")
    if days != 1:
        st.caption("多日涨幅取自腾讯证券快照，复权口径由数据源决定。")
    leaders = market_hotspots.ranking(quotes[quotes[order].gt(0)], by=order)
    if not available:
        st.info("本次快照未提供所选周期的涨跌幅。")
    elif leaders.empty:
        st.info("本次快照中没有录得上涨的股票。")
    else:
        # 新快照重置行选择，避免旧行号指向另一只股票。
        selection = _table(leaders, key=f"market_leaders_{days}_{stock['fetched_at'].isoformat()}",
                           on_select="rerun", selection_mode="single-row").selection.rows
        has_selection = bool(selection) and 0 <= selection[0] < len(leaders)
        if st.button("打开个股分析", key="open_market_stock", disabled=not has_selection):
            st.session_state["stock_from_market"] = leaders.iloc[selection[0]]["代码"]
            st.switch_page("streamlit_app.py")


def _show_industry(industry, days, *, cached):
    _caption(industry, cached=cached)
    return_column = market_hotspots.PERIOD_RETURNS.get(days, _RETURN)
    amount_column = market_hotspots.PERIOD_AMOUNTS.get(days, _AMOUNT)
    quotes = industry["quotes"]
    if days != 1:
        dates = industry["dates"]
        if len(dates) <= days:
            st.info("行业日线交易日不足，暂时无法计算所选周期。")
            return
        st.caption(f"统计区间 {dates[-days]} 至 {dates[-1]} · 涨幅基于 {dates[-days - 1]} 收盘价")
        quotes = quotes[["行业", return_column, amount_column]]
    order = st.radio("行业排序", [return_column, amount_column], horizontal=True, key=f"industry_order_{days}")
    ranked = market_hotspots.ranking(quotes, by=order)
    st.caption(f"所选指标可用 {quotes[order].count():,} / {len(quotes):,} 个同花顺行业。")
    if ranked.empty:
        st.info("暂无可按该指标排序的行业。")
        return
    values = ranked[order]
    colors = ["#dc2626" if value > 0 else "#059669" if value < 0 else "#64748b" for value in values]
    chart = go.Figure(go.Bar(
        x=values, y=ranked["行业"], orientation="h",
        marker_color=colors if order == return_column else "#0f766e",
        hovertemplate="%{y} %{x:.2f}" + ("%" if order == return_column else " 亿元") + "<extra></extra>",
    ))
    chart.update_yaxes(autorange="reversed")
    chart.update_layout(height=350, margin={"l": 12, "r": 12, "t": 12, "b": 24}, xaxis_title=order)
    st.plotly_chart(chart, width="stretch")
    _table(ranked)


def _render_rankings():
    state = st.session_state
    jobs = state.setdefault("market_ranking_jobs", {})
    snapshots = state["market_rankings"]
    failed = state.setdefault("market_rankings_failed", set())
    not_saved = state.setdefault("market_rankings_not_saved", set())
    cached = state["market_rankings_restored"]
    was_refreshing = bool(jobs)
    for label, job in tuple(jobs.items()):
        if not job.done():
            continue
        del jobs[label]
        try:
            snapshot, saved = job.result()
        except Exception:
            failed.add(label)
            continue
        snapshots[label] = snapshot
        cached.discard(label)
        if saved:
            not_saved.discard(label)
        else:
            not_saved.add(label)
    if was_refreshing and not jobs:
        st.rerun()  # 结束后移除轮询，重新启用刷新按钮。

    days = st.selectbox("榜单周期", list(_PERIODS), format_func=_PERIODS.get, key="ranking_period")
    industry_key = "行业" if days == 1 else market_hotspots.HISTORICAL_INDUSTRY
    if st.button("刷新榜单", key="refresh_market_rankings", type="primary", disabled=bool(jobs)):
        jobs.update(market_rankings.start_rankings_refresh(multi_day=days != 1))
        failed.difference_update(jobs)
        st.rerun()
    if jobs:
        st.caption("刷新期间仍可查看已有榜单。多日行业榜需要下载各行业日线，耗时较长。"
                   if market_hotspots.HISTORICAL_INDUSTRY in jobs else "刷新期间仍可查看已有榜单。")

    if not ({"个股", industry_key} & (snapshots.keys() | jobs.keys() | failed)):
        st.info("点击「刷新榜单」获取个股和行业行情。")
        return

    for label, title, show in (("个股", "沪深京 A 股领涨前 10", _show_stocks),
                               (industry_key, "行业热度前 10", _show_industry)):
        st.subheader(title)
        snapshot = snapshots.get(label)
        previous = "当前显示上次成功的数据。" if snapshot else "暂时没有可用数据。"
        if label in jobs:
            st.info(f"正在刷新{label}榜…" + (previous if snapshot else ""))
        elif label in failed:
            st.warning(f"{label}榜刷新失败。{previous}")
        elif not snapshot:
            st.info(f"点击「刷新榜单」获取{label}数据。")
        if label in not_saved:
            st.warning("榜单暂时无法保存到本机，当前仍可查看已获取的数据。")
        if snapshot:
            show(snapshot, days, cached=label in cached)


def render():
    st.set_page_config(page_title="StockPilot · 市场热点", layout="wide")
    st.page_link("streamlit_app.py", label="返回首页", icon=":material/arrow_back:")
    st.title("市场热点")
    state = st.session_state
    if "market_rankings_restored" not in state:
        cached, damaged = market_rankings.load_rankings()
        previous = state.get("market_rankings", {})
        state["market_rankings"] = {**cached, **previous}
        state["market_rankings_restored"] = set(cached) - previous.keys()
        state["market_rankings_cache_damaged"] = damaged
    if state["market_rankings_cache_damaged"]:
        st.warning("部分本地榜单无法读取，可以刷新获取行情。")
    st.fragment(_render_rankings, run_every=1.0 if state.get("market_ranking_jobs") else None)()


if __name__ == "__main__":
    render()
