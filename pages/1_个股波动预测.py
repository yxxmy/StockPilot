"""个股波动预测页面。"""

import streamlit as st

from ui import forecast_service, service
from ui.forecast_view import show_results


_SOURCES = {"auto": "优先用已保存行情", "tencent": "联网获取 · 腾讯证券", "eastmoney": "联网获取 · 东方财富"}


def _metadata(snapshot):
    return snapshot["body"]["metadata"]


def _saved_order(snapshot):
    metadata = _metadata(snapshot)
    return metadata["data_kind"] == "live", metadata["actual_range"][-1], metadata["fetched_at"]


def render():
    st.set_page_config(page_title="StockPilot · 个股波动预测", page_icon="📉", layout="wide")
    st.page_link("streamlit_app.py", label="返回首页", icon=":material/arrow_back:")
    st.title("个股波动预测")
    st.caption("估计下一交易日股价可能波动多大，并查看用过去行情检验的表现。")

    entries, errors = forecast_service.snapshots()
    saved = sorted((snapshot for _, snapshot in entries), key=_saved_order, reverse=True)
    default = _metadata(saved[0])["symbol"] if saved else "600519"
    if incoming := st.session_state.pop("forecast_stock_from_analysis", None):
        st.session_state["forecast_stock"] = incoming
        st.session_state.pop("forecast_error", None)
        previous = st.session_state.get("forecast_result")
        if previous and previous["experiment"]["data_metadata"]["symbol"] != incoming:
            st.session_state.pop("forecast_result")
    st.session_state.setdefault("forecast_stock", default)
    query = st.text_input("股票代码或简称", value=None, key="forecast_stock", max_chars=60,
                          placeholder="例如 600519 或 贵州茅台")
    matching = [snapshot for snapshot in saved if _metadata(snapshot)["symbol"] == query.strip()]
    if matching:
        st.caption(f"已有此股票的行情，最新保存版本截至 {_metadata(matching[0])['actual_range'][-1]}。")
    else:
        st.caption("首次预测会联网获取历史行情，通常需要约 3 年以上的交易记录。")
    if errors:
        st.warning(f"有 {errors} 份已保存行情无法读取。")

    start, end = forecast_service.default_range()
    selected = None
    refresh = False
    with st.expander("更多设置"):
        source = st.selectbox("行情来源", list(_SOURCES), format_func=_SOURCES.get)
        if source == "auto" and len(matching) > 1:
            versions = {snapshot["snapshot_id"]: snapshot for snapshot in matching}
            version = st.selectbox(
                "已保存的行情版本", list(versions),
                format_func=lambda key: " 至 ".join(_metadata(versions[key])["actual_range"])
                + " · 保存于 " + _metadata(versions[key])["fetched_at"][:19].replace("T", " "),
            )
            selected = versions[version]
        if source != "auto":
            dates = st.columns(2)
            start = dates[0].date_input("开始日期", start)
            end = dates[1].date_input("结束日期", end)
            refresh = st.checkbox("重新下载行情")
        force = st.checkbox("重新计算已有结果")

    if st.button("开始预测", type="primary"):
        st.session_state.pop("forecast_error", None)
        try:
            with st.spinner("正在准备行情并检查过去的预测表现…", show_time=True):
                symbol, _ = service.resolve_stock(st.session_state, query)
                chosen = selected
                if source == "auto" and chosen is None:
                    chosen = next((item for item in saved if _metadata(item)["symbol"] == symbol), None)
                if chosen is None:
                    provider = "tencent" if source == "auto" else source
                    chosen = forecast_service.acquire(st.session_state, symbol, start.isoformat(), end.isoformat(),
                                                      provider, refresh)
                forecast_service.run_once(st.session_state, chosen, force)
        except ValueError as exc:
            st.session_state["forecast_error"] = service.public_text(exc)
        except Exception:
            st.session_state["forecast_error"] = "暂时无法完成计算。请检查行情来源或运行环境后重试。"

    bundle = st.session_state.get("forecast_result")
    if error := st.session_state.get("forecast_error"):
        st.error(error)
        if bundle:
            st.info("下方显示的是上一次完成的预测。")
    if bundle:
        show_results(bundle["experiment"])


render()
