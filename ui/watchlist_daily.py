"""自选研究的收盘日报和站内提醒。"""

from datetime import datetime

import pandas as pd
import streamlit as st

from memory import MemoryStoreError
from memory.watchlists import RULE_LABELS
from tools.market_hotspots import BEIJING
from tools import watchlist_daily as daily


def _show_rules(store, group_id, members):
    with st.expander("管理提醒条件"):
        if members:
            with st.form(f"add_daily_alert_{group_id}"):
                stock = st.selectbox("提醒股票", list(members), format_func=lambda code: f"{code} {members[code]}".strip())
                kind = st.selectbox("提醒条件", list(RULE_LABELS), format_func=RULE_LABELS.__getitem__)
                threshold = st.number_input("阈值", min_value=0.01, value=1.00, step=0.01)
                if st.form_submit_button("保存提醒条件"):
                    store.set_alert(group_id, stock, kind, threshold)
                    st.success("提醒条件已保存，将用于下一份日报。")
        rules = store.alerts(group_id)
        if rules:
            labels = [f"{rule['symbol']} · {RULE_LABELS[rule['kind']]} {rule['threshold']:g}" for rule in rules]
            with st.form(f"remove_daily_alert_{group_id}"):
                selected = st.selectbox("已设置的提醒", list(range(len(rules))), format_func=labels.__getitem__, index=None)
                if st.form_submit_button("移除提醒条件") and selected is not None:
                    rule = rules[selected]
                    store.remove_alert(group_id, rule["symbol"], rule["kind"])
                    st.rerun()


def _show_report(report):
    rows = report["rows"]
    changes = [row["change"] for row in rows if row.get("change") is not None]
    st.caption(f"{sum(value > 0 for value in changes)} 涨 · {sum(value < 0 for value in changes)} 跌 · "
               f"{changes.count(0)} 平 · {len(rows) - len(changes)} 只缺少涨跌幅")
    table = pd.DataFrame([
        {"代码": row["symbol"], "名称": row["name"], "收盘价（元）": row.get("close"), "涨跌幅（%）": row.get("change"),
         "20 日历史波动（%）": row.get("volatility"), "波动变化（百分点）": row.get("volatility_delta"),
         "状态": row["status"], "来源": row.get("source")}
        for row in rows
    ])
    numeric = ["收盘价（元）", "涨跌幅（%）", "20 日历史波动（%）", "波动变化（百分点）"]
    table[numeric] = table[numeric].astype(float)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        name: st.column_config.NumberColumn(format="%.2f") for name in numeric
    })
    st.caption("日线采用不复权价格。20 日历史波动为日对数收益率的样本标准差，可能受除权除息影响。")
    if report["alerts"]:
        st.subheader("触发的提醒")
        for item in report["alerts"]:
            st.text(f"{item['symbol']} {item['name']} · {RULE_LABELS[item['kind']]} {item['threshold']:g} · 实际 {item['value']:.2f}")
    else:
        st.caption("这份日报未触发提醒。")


@st.fragment(run_every=60)
def show_alert_banner(store, group_id):
    dates = store.daily_dates(group_id)
    if dates and (latest := store.read_daily(group_id, dates[0]))["alerts"]:
        st.info(f"{dates[0]} 有 {len(latest['alerts'])} 条提醒，可在「日报与提醒」查看。")


@st.fragment(run_every=60)
def _show_saved_dailies(store, group_id):
    dates = store.daily_dates(group_id)
    if dates:
        selected = st.selectbox("日报日期", dates, key=f"watchlist_daily_date_{group_id}")
        _show_report(store.read_daily(group_id, selected))
    else:
        st.info("暂无收盘日报。")


def show_daily(store, group_id, members):
    automatic, generate = st.columns(2)
    enabled = group_id in store.automatic_groups()
    if automatic.button("关闭自动日报" if enabled else "开启自动日报", key=f"toggle_daily_{group_id}"):
        store.set_automatic(group_id, not enabled)
        daily.ensure_worker(store)
        st.rerun()
    create = generate.button("生成最近收盘日报", key=f"generate_daily_{group_id}", disabled=not members)
    st.caption(f"自动日报{'已开启' if enabled else '已关闭'} · 北京时间 15:30 后每 15 分钟检查 · StockPilot 运行期间 · 站内提醒")
    _show_rules(store, group_id, members)

    if create:
        now = datetime.now(BEIJING)
        try:
            with st.spinner("正在核对交易日和收盘行情…"):
                dates = daily.completed_dates(now)
                report = daily.generate_dailies(store, [group_id], dates, now).get(group_id)
            if report:
                st.session_state[f"watchlist_daily_date_{group_id}"] = report["date"]
            else:
                st.warning("暂未取得可核对的收盘行情，请稍后再试。")
        except MemoryStoreError:
            raise
        except Exception:
            st.warning("日报正在生成或行情暂不可用，请稍后再试。")

    _show_saved_dailies(store, group_id)
