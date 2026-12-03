"""运行：python -m streamlit run streamlit_app.py --server.address 127.0.0.1"""

from datetime import date, timedelta, datetime, timezone
from html import escape
from pathlib import Path
from time import monotonic
from uuid import uuid4
import streamlit as st

from agents.deepseek import AgentError
from ui.announcement_search import search_announcements, show_announcement_search, show_rag_facts
from ui.report_view import show_report
from memory import MemoryStoreError
from memory.watchlists import WatchlistStore
from ui import service
from ui.charts import market_chart
from agents.diagnostics import diagnostic
from tools.watchlist_daily import ensure_worker


def external_text(value):
    # 外部正文用纯文本显示，避免把PDF里的HTML、图片或指令当作页面行为。
    st.text(service.public_text(value))


def _queue_quick_analysis():
    st.session_state["home_quick_requested"] = True


def _open_result_announcements(symbol):
    lookup = st.session_state.get("announcement_search", {})
    if lookup.get("symbol") != symbol:
        st.session_state.pop("announcement_search", None)
    st.session_state["rag_tab_default"] = True
    st.session_state["home_analysis_tab"] = "RAG原文"


def _show_watchlist_add(symbol, name):
    try:
        store = WatchlistStore()
        groups = store.groups()
        if not groups:
            creation = st.empty()
            with creation.container():
                group_name = st.text_input("新分组名称", "长期观察", max_chars=40)
                create = st.button("创建分组并加入", type="primary", width="stretch")
            if not create:
                return
            store.create(group_name, initial_stock=(symbol, name))
            creation.empty()
            st.success("已创建分组并加入自选。")
            return

        group = st.selectbox("加入哪个分组", list(groups), format_func=groups.__getitem__)
        if st.button("确认加入", type="primary", width="stretch"):
            if store.add(group, symbol, name):
                st.success(f"已加入「{service.public_text(groups[group])}」。")
            else:
                st.info("这只股票已在该分组。")
    except (MemoryStoreError, ValueError) as exc:
        st.warning(service.public_text(exc))


def _show_result_actions(symbol, name):
    with st.container(horizontal=True, gap="small", key="home-result-actions"):
        picker = st.popover("加入自选", icon=":material/bookmark_add:",
                            key=f"home_watchlist_picker_{symbol}", on_change="rerun")
        if picker.open:
            with picker:
                _show_watchlist_add(symbol, name or "")
        if st.button("预测波动", icon=":material/show_chart:", key="home_open_forecast"):
            st.session_state["forecast_stock_from_analysis"] = symbol
            st.switch_page("pages/1_个股波动预测.py")
        st.button("查公告", icon=":material/description:", key="home_open_announcements",
                  on_click=_open_result_announcements, args=(symbol,))


def _show_result_announcement_form(symbol):
    with st.form(f"home_result_announcement_{symbol}", border=False):
        question = st.text_input("公告问题或关键词", max_chars=500,
                                 placeholder="例如：2025 年度分红的股权登记日是哪一天？")
        submit = st.form_submit_button("查询公告原文", type="primary", icon=":material/search:")
    if submit:
        search_announcements(symbol, question, query_original=True)
        st.session_state["rag_tab_default"] = True


def render():
    st.set_page_config(page_title="StockPilot · 股票分析", page_icon="📈", layout="wide")
    ensure_worker()
    st.html(Path(__file__).with_name("ui") / "home.css")
    with st.container(key="home-brand"):
        st.markdown("**StockPilot**")
    home_links = (
        ("pages/3_市场日报.py", "市场日报", ":material/description:"),
        ("pages/2_市场热点.py", "市场热点", ":material/local_fire_department:"),
        ("pages/1_个股波动预测.py", "个股波动预测", ":material/show_chart:"),
        ("pages/4_自选研究.py", "自选研究", ":material/bookmarks:"),
    )
    with st.container(key="home-shortcuts"):
        for column, (page, label, icon) in zip(st.columns(len(home_links)), home_links):
            with column:
                st.page_link(page, label=label, icon=icon, width="stretch")

    headline = st.empty()
    stock_from_market = st.session_state.pop("stock_from_market", None)
    if stock_from_market:
        st.session_state["symbol"] = stock_from_market
    quick_requested = st.session_state.pop("home_quick_requested", False)
    if quick_requested:
        st.session_state["symbol"] = st.session_state["home_quick_symbol"]
    st.session_state.setdefault("symbol", "600519")
    today = date.today()
    year_ago = today - timedelta(days=365)
    with st.sidebar:
        st.subheader("分析设置")
        with st.form("analysis", enter_to_submit=False):
            stock_query = st.text_input("股票代码或名称", value=None, key="symbol", max_chars=60,
                help="输入六位 A 股代码或股票简称，例如 600519 或 贵州茅台。输入部分简称可查看候选。")
            start = st.date_input("开始日期", year_ago, key="start")
            end = st.date_input("结束日期", today, key="end")
            mode = st.selectbox("分析模式", ["本地规则", "DeepSeek"], key="mode",
                help="DeepSeek 使用本机配置的 API 密钥，可能产生费用。相同参数会复用本次会话中已成功的结果。")
            research = st.checkbox("启用财务新闻研究", key="research")
            question = st.text_area("财报或公告正文问题（可选）", key="question", max_chars=500, height=88,
                placeholder="例如：2025 年年度报告中，营业收入是多少？同比增长了多少？",
                help="写明公告年份和想查的内容，再点击「查询公告原文」。")
            submitted = st.form_submit_button("开始分析", type="primary", width="stretch")
            search_action, original_action = st.columns(2, gap="small")
            find_requested = search_action.form_submit_button("查找公告", width="stretch")
            original_requested = original_action.form_submit_button("查询公告原文", width="stretch")
    if find_requested or original_requested:
        search_announcements(stock_query, question, query_original=original_requested)
        st.session_state["rag_tab_default"] = True
        st.session_state["home_analysis_tab"] = "RAG原文"
    if quick_requested:
        start, end, mode, research, question = year_ago, today, "本地规则", False, ""
    if submitted or quick_requested:
        st.session_state["rag_tab_default"] = False
        st.session_state["home_analysis_tab"] = "行情与指标"
        # 每次显式提交有独立标识；rerun只展示，不创建新请求。
        attempt = {"id": uuid4().hex[:8], "time": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": stock_query, "mode": mode, "status": "执行中"}
        st.session_state["last_attempt"] = attempt
        started = monotonic()
        st.session_state.pop("analysis_error", None)
        st.session_state.pop("failure_diagnostic", None)
        try:
            with st.spinner(f"任务 {attempt['id']}：正在查询股票并准备分析，请等待…"):
                symbol, name = service.resolve_stock(st.session_state, stock_query)
                attempt["symbol"] = f"{name}（{symbol}）" if name else symbol
                fresh = service.analyze_once(st.session_state, symbol, start.isoformat(), end.isoformat(), mode, research, question)
                completed = st.session_state["result"]
                completed["stock_name"] = name or completed.get("stock_name") or service.stock_display_name(st.session_state, symbol)
            if not fresh:
                st.info("已复用本会话相同参数的成功结果，没有重复请求或保存。")
        except ValueError as exc:
            st.session_state.analysis_error = service.public_text(exc)
        except MemoryStoreError as exc:
            st.session_state.analysis_error = "报告保存失败，请检查本地数据库及历史记录。不会自动重试分析。"
            st.session_state.failure_diagnostic = getattr(exc, "diagnostic", None)
        except AgentError as exc:
            st.session_state.analysis_error = "分析未成功完成，不会自动重试。"
            st.session_state.failure_diagnostic = getattr(exc, "diagnostic", None)
        except Exception:
            st.session_state.analysis_error = "分析服务暂时不可用，请检查本机依赖及网络后手动重试。"
        finally:
            attempt["elapsed"] = round(monotonic() - started, 2)
            attempt["status"] = "失败" if st.session_state.get("analysis_error") else "完成" if fresh else "复用成功结果"
    result = st.session_state.get("result")
    stock_title = "个股分析"
    if result:
        symbol = result["symbol"]
        if "stock_name" not in result:
            result["stock_name"] = service.stock_display_name(st.session_state, symbol)
        name = result["stock_name"]
        stock_title = f"{name}（{symbol}）" if name else symbol
    headline.html(f"<h1>{escape(service.public_text(stock_title))}</h1>")
    attempt = st.session_state.get("last_attempt")
    if st.session_state.get("analysis_error"):
        st.error(st.session_state.analysis_error)
        if attempt:
            st.caption(f"失败任务 {attempt['id']} · {service.public_text(attempt['symbol'])} · {attempt['mode']}")
        failure = st.session_state.get("failure_diagnostic")
        if isinstance(failure, dict):
            safe = diagnostic(failure.get("failed_node"), failure.get("category"), failure.get("trace", []))
            st.text(f"失败位置：{safe['failed_node']} · 错误类别：{safe['category']}\n{safe['message']}")
            st.text("本次失败的实际执行轨迹：\n" + ("\n".join(safe["trace"]) or "尚未进入工作流，无节点执行记录。"))
            if safe["failed_node"] == "persistence":
                st.caption("工作流已结束，失败发生于图外SQLite保存阶段；上述trace不是新的存储节点。")
        if st.session_state.get("result"):
            st.info("下方保留的是上一次成功分析，本次失败没有替换该结果。")
    if result:
        _show_result_actions(result["symbol"], result["stock_name"])
    with st.container(key="home-analysis"):
        market, report, rag, history = st.tabs(["行情与指标", "报告与执行轨迹", "RAG原文", "历史报告"],
            key="home_analysis_tab", on_change="rerun")
    with market:
        if result:
            data = result["history"]
            cols = st.columns(3)
            cols[0].metric("最新收盘价（元）", f"{data.iloc[-1]['close']:.2f}", border=True)
            cols[1].metric("实际行情截止日期", f"{data['date'].max():%Y-%m-%d}", border=True)
            cols[2].metric("真实交易记录", len(data), border=True)
            facts = result["market_facts"]
            source = facts.get("source") or "来源未记录"
            source_note = facts.get("source_warning")
            source_line = f"来源：{source} · 不复权 · 成交量单位手"
            if source_note:
                source_line += f" · {source_note}"
            st.caption(source_line)
            st.caption("指标使用开始日前最多365个自然日的真实历史预热，仅展示所选区间；历史不足留空。")
            st.plotly_chart(market_chart(data), width="stretch")
            with st.expander("查看行情与指标明细"):
                st.dataframe(data, hide_index=True, width="stretch")
        else:
            with st.container(key="home-quick-start"):
                st.markdown("### 选择一只股票")
                with st.form("home-quick-analysis", border=False):
                    query_column, action_column = st.columns([4, 1], gap="small", vertical_alignment="center")
                    query_column.text_input("快捷分析股票", value=st.session_state["symbol"],
                        key="home_quick_symbol", max_chars=60, label_visibility="collapsed",
                        placeholder="股票代码或名称，例如 600519 或 贵州茅台")
                    action_column.form_submit_button("快速分析", type="primary", width="stretch",
                        icon=":material/arrow_forward:", on_click=_queue_quick_analysis)
                st.caption("近一年行情 · 本地规则。日期和分析模式可在侧栏设置。")
    with report:
        if result:
            show_report(result["report"], result=result, scope="current")
            with st.expander("查看实际执行轨迹"):
                st.caption("已保存报告 · " + result["report_id"])
                st.caption(f"请求区间 {result['start_date']} 至 {result['end_date']}")
                if attempt and not st.session_state.get("analysis_error"):
                    st.caption(f"最近提交 {attempt['time']}（北京时间） · 任务 {attempt['id']} · {attempt['mode']} · {attempt['status']} · 耗时 {attempt.get('elapsed', 0):.2f} 秒")
                external_text("\n".join(f"{i}. {step}" for i, step in enumerate(result.get("trace", []), 1)))
            sources = [("财务", result.get("financial_facts"))]
            sources += [(label, result.get("news_facts", {}).get(key)) for label, key in [("新闻", "news"), ("公告", "notices")]]
            gaps = [(label, source) for label, source in sources if source is not None and source.get("status") != "ok"]
            if gaps:
                with st.expander("部分研究数据缺失 · " + "、".join(label for label, _ in gaps)):
                    for label, source in gaps:
                        st.warning(service.public_text(f"{label} · {source.get('coverage', '')} {source.get('error', '')}".strip()))
        else:
            st.info("暂无报告，请先开始分析。")
    with rag:
        if result:
            _show_result_announcement_form(result["symbol"])
        lookup = st.session_state.get("announcement_search", {})
        lookup_active = st.session_state.get("rag_tab_default") and "question" in lookup
        show_lookup = lookup and (lookup_active or "question" not in lookup)
        if show_lookup:
            show_announcement_search()
        facts = result.get("rag_facts") if result else None
        if not lookup_active and facts:
            st.subheader("本地 PDF 原文")
            show_rag_facts(facts)
        elif not show_lookup and not result:
            st.info("填写股票和正文问题，点击「查询公告原文」。")
    with history:
        st.subheader("已保存的分析报告")
        filter_symbol = st.text_input("历史股票筛选（留空为全部）", key="history_symbol", max_chars=6)
        try:
            if filter_symbol and (len(filter_symbol) != 6 or not filter_symbol.isascii() or not filter_symbol.isdigit()):
                st.info("历史筛选请输入六位数字。")
            else:
                rows = service.list_reports(filter_symbol or None)
                if not rows:
                    st.info("暂无匹配的历史报告。")
                else:
                    st.dataframe(rows, hide_index=True, width="stretch")
                    labels = {row["id"]: f"{row['symbol']} · {row['generated_at']} · {row['mode']} · 截止{row['market_end_date']}" for row in rows}
                    chosen = st.selectbox("查看完整历史报告", list(labels), format_func=labels.get, key="report_id")
                    saved = service.read_report(chosen)
                    if saved:
                        show_report(saved["report"], scope="history")
                    else:
                        st.warning("该报告已不存在，请刷新历史列表。")
        except Exception:
            st.error("历史报告暂时无法读取，请检查本机数据库。历史查询不会调用行情接口或模型。")


if __name__ == "__main__":
    render()
