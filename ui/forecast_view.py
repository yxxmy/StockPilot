"""展示单只股票的波动预测和历史检验。"""

import json

import pandas as pd
import streamlit as st

from forecasting.evaluation import experiment_figure
from forecasting.models import GarchVariance, RollingVariance

_MODELS = {RollingVariance.name: "20 日历史法", GarchVariance.name: "GARCH 波动模型"}


def show_results(experiment):
    metadata = experiment["data_metadata"]
    start, end = metadata["actual_range"]
    st.subheader(f"{metadata['symbol']} · 下一交易日的波动估计")
    st.caption(f"根据 {start} 至 {end} 的行情计算 · {metadata['source_name']}")
    if metadata["data_kind"] == "test_sample":
        st.warning("当前使用示例数据。")

    prediction = experiment.get("next_observation")
    if prediction:
        for column, (name, label) in zip(st.columns(2), _MODELS.items()):
            model = prediction["predictions"][name]
            value = f"{model['stddev']:.2f}%" if model["status"] == "ok" else "暂无法估计"
            column.metric(label, value)
        st.caption(f"预测对应 {prediction['origin_date']} 收盘之后的下一条交易日行情。数值越高，表示预计波动越大。")
    else:
        st.info("点击「开始预测」可用这份行情计算下一交易日的估计。")

    st.subheader("过去预测得怎么样")
    test = experiment["summary"]["test"]
    paired = test["paired_count"]
    if paired:
        st.caption(f"最近 {test['target_count']} 个历史测试日里，有 {paired} 天两种方法都算出了结果。")
        baseline = test["models"][RollingVariance.name]["paired_metrics"]
        garch = test["models"][GarchVariance.name]["paired_metrics"]
        if all(baseline[score] < garch[score] for score in ("mse", "qlike")):
            st.write("在这些日期上，20 日历史法的两项误差都更低。")
        elif all(garch[score] < baseline[score] for score in ("mse", "qlike")):
            st.write("在这些日期上，GARCH 波动模型的两项误差都更低。")
        else:
            st.write("两项误差没有给出一致的优胜方法。")
    else:
        st.info("历史测试中，两种方法都成功算出结果的日期为 0，暂时无法比较。")

    with st.expander("查看历史对照图"):
        st.caption("灰线是后来实际发生的涨跌幅大小，彩色线是当天之前算出的波动估计。")
        st.plotly_chart(experiment_figure(experiment), width="stretch")
    with st.expander("查看误差、数据来源和计算明细"):
        for split, label in (("validation", "验证段"), ("test", "测试段")):
            st.markdown(f"**{label}**")
            metrics = []
            for name, stats in experiment["summary"][split]["models"].items():
                scores = stats["paired_metrics"] or {}
                metrics.append({
                    "方法": _MODELS[name], "成功数": stats["success_count"], "失败数": stats["failure_count"],
                    "共同日期 MSE": scores.get("mse"), "共同日期 QLIKE": scores.get("qlike"),
                })
            st.dataframe(pd.DataFrame(metrics), hide_index=True)
        st.caption(f"行情获取时间 {metadata['fetched_at']} · 前复权 · {metadata['record_count']} 条价格")
        st.text(metadata["limitation"] + "\n" + experiment["limitation"])
        st.json({"配置": experiment["config"], "逐日记录": experiment["rows"]}, expanded=False)
        st.download_button(
            "下载完整计算记录", json.dumps(experiment, ensure_ascii=False, indent=2, allow_nan=False),
            file_name=f"forecast_{experiment['run_id']}.json", mime="application/json",
        )
