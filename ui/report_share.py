"""制作可离线阅读的简报，网页和导出共用数值口径。"""

from html import escape
from math import isfinite

from tools.market_hotspots import PERIOD_RETURNS
from tools.report_industry import RANKING_SOURCE
from ui.report_events import event_date_range, official_reference_links
from ui.service import public_text


def _number(value):
    return value if type(value) in (int, float) and isfinite(value) else None


def _comparison(value, reference):
    rounded, baseline = round(value, 2), round(reference, 2)
    if rounded == baseline:
        return "等于" if value == reference else "接近"
    return "高于" if rounded > baseline else "低于"


def market_takeaway(market):
    """从本次报告的行情数字生成一句可核对的结论。"""
    latest = market["latest"]
    close = _number(latest.get("close"))
    average = _number(latest.get("ma20"))
    ratio = _number(latest.get("volume_ratio"))
    statements = []
    if close is not None and average is not None:
        statements.append(f"收盘价{_comparison(close, average)} 20 日均线")
    if ratio is not None and ratio >= 0:
        statements.append(f"成交量{_comparison(ratio, 1)}此前 5 个交易日均量")
    if not statements and close is not None:
        statements.append(f"最新收盘价为 {close:,.2f} 元")
        if change := _number(latest.get("pct_change")):
            if round(change, 2) != 0:
                statements.append(f"较上一交易日{'上涨' if change > 0 else '下跌'} {abs(change):.2f}%")
    return "，".join(statements) + "。" if statements else ""


def summary_metrics(market, risk):
    latest = market.get("latest")
    dates = market.get("actual_range")
    if not isinstance(latest, dict) or not isinstance(dates, list) or len(dates) != 2:
        return []
    close = _number(latest.get("close"))
    if close is None:
        return []

    change = _number(latest.get("pct_change"))
    average = _number(latest.get("ma20"))
    position = "20 日均线暂无数据"
    if average is not None:
        position = f"20 日均线 {average:,.2f} 元"
    volume = _number(latest.get("volume"))
    volume_text = f"{volume:,.2f}".rstrip("0").rstrip(".") + " 手" if volume is not None else "暂无数据"
    ratio = _number(latest.get("volume_ratio"))
    volume_note = "前 5 日均量暂无数据" if ratio is None else f"前 5 日均量的 {ratio:.2f} 倍"
    drawdown = _number(risk.get("max_drawdown_pct"))
    records = _number(market.get("record_count"))
    drawdown_text = "暂无数据"
    drawdown_note = "回撤数据不足"
    if drawdown is not None and records is not None and records > 1:
        drawdown_text = f"{abs(drawdown):.2f}%"
        drawdown_note = "按日收盘价计算"
    return [
        ("收盘价", f"{close:,.2f} 元", None if change is None else f"{change:+.2f}% 较昨收", position),
        ("当日成交量", volume_text, None, volume_note),
        ("区间最大回撤", drawdown_text, None, drawdown_note),
    ]


def industry_details(context):
    metrics = {item["days"]: item for item in context["metrics"]}
    details = []
    for days in PERIOD_RETURNS:
        item = metrics.get(days)
        if item is None:
            details.append(f"近 {days} 个交易日暂无可用排名。")
        else:
            details.append(f"近 {days} 个交易日 {item['value']:+.2f}% · 第 {item['rank']} / {item['count']} 名"
                           f"（{item['start']:%Y-%m-%d} 收盘至 {context['end']:%Y-%m-%d} 收盘）")
    return details


INDUSTRY_METHOD = "按同花顺行业指数收盘价计算累计涨跌幅，仅对同一周期有完整数据的行业排名。"
INDUSTRY_MEMBERSHIP = "归属根据当前公开成分股名单核对。"
INDUSTRY_MANUAL = "行业由用户选作对照。"


def _safe(value):
    return escape(public_text(value))


def share_html(market, metrics, events, industry, *, references=()):
    title = _safe(f"{market.get('symbol', '')} · 个股研究简报")
    first, last = market["actual_range"]
    source = _safe(market.get("source") or "来源未记录")
    source_note = f'<p class="meta">{_safe(market["source_warning"])}</p>' if market.get("source_warning") else ""
    takeaway = f'<p class="takeaway">{_safe(market_takeaway(market))}</p>'
    cards = "".join(
        f'<article><h3>{_safe(label)}</h3><strong>{_safe(value)}</strong>'
        f'<p>{_safe(delta + " · " if delta else "")}{_safe(note)}</p></article>'
        for label, value, delta, note in metrics
    )
    industry_section = ""
    if industry:
        membership = industry["membership"]
        ranks = "".join(f"<li>{_safe(line)}</li>" for line in industry_details(industry))
        attribution = (f'<a href="{_safe(membership["source"])}">成分股名单</a> · {INDUSTRY_MEMBERSHIP}'
                       if membership else INDUSTRY_MANUAL)
        industry_section = (f'<section><h2>行业背景</h2><h3>{_safe(industry["name"])}</h3><ul>{ranks}</ul>'
                            f'<p>{INDUSTRY_METHOD} <a href="{RANKING_SOURCE}">同花顺行业</a> · {attribution}</p></section>')

    event_body = "".join(
        f'<article><p class="meta">{_safe(item["kind"])} · {item["stamp"]:%Y-%m-%d}</p>'
        f'<h3>{_safe(item["title"])}</h3>'
        + (f'<p>{_safe(item["excerpt"])}</p>' if item["kind"] == "财务披露" and item.get("excerpt") else "")
        + f'<p><a href="{_safe(item["url"])}">{_safe(item["source"])}</a></p></article>'
        for item in events
    )
    span = event_date_range(market)
    event_span = f'<p class="meta event-span">事件筛选区间 {span[0]} 至 {span[1]}</p>' if span else ""
    event_section = f'<section class="events"><h2>近期事件</h2>{event_span}{event_body}</section>' if event_body else ""
    public_links = "".join(f'<li><a href="{_safe(url)}">{_safe(label)}</a></li>'
                           for label, url in official_reference_links(references))
    citations = f'<section><h2>可核对的公告原文</h2><ul>{public_links}</ul></section>' if public_links else ""
    content = f"""
<header><p class="meta">StockPilot</p><h1>{title}</h1>
<p class="meta">行情区间 {_safe(first)} 至 {_safe(last)} · {source} · 不复权</p>{source_note}</header>
<section><h2>行情摘要</h2>{takeaway}<div class="cards">{cards}</div></section>
{citations}{event_section}{industry_section}"""
    return brief_document(title, content)


def brief_document(title, content):
    """为已转义的简报内容套用离线可读的 HTML 布局。"""
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  body {{ margin: 0; background: #f3f7f7; color: #142728; font: 16px/1.65 system-ui, "Microsoft YaHei", sans-serif; }}
  main {{ max-width: 58rem; margin: auto; padding: clamp(1rem, 5vw, 3.25rem); }}
  header {{ border-bottom: 3px solid #176c62; padding-bottom: 1.25rem; }}
  h1 {{ font-size: clamp(1.9rem, 5vw, 3rem); line-height: 1.2; margin: 0 0 .5rem; }}
  h2 {{ margin: 0 0 .75rem; font-size: 1.25rem; }}
  h3 {{ margin: 0 0 .35rem; font-size: 1rem; }}
  p {{ margin: .45rem 0 0; overflow-wrap: anywhere; }}
  section {{ margin-top: 1.8rem; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(15rem, 100%), 1fr)); gap: .8rem; }}
  .takeaway {{ margin: 0 0 1rem; padding: .8rem 1rem; border-radius: .6rem; background: #e6f3ef;
    color: #134d46; font-size: 1.12rem; font-weight: 650; }}
  article {{ background: white; border: 1px solid #cbdad8; border-radius: .6rem; padding: 1rem; break-inside: avoid; }}
  .events article + article {{ margin-top: .65rem; }}
  .meta {{ color: #455b5a; }}
  article .meta {{ margin: 0 0 .4rem; }}
  .event-span {{ margin: 0 0 .75rem; }}
  .lists {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(18rem, 100%), 1fr)); gap: .8rem; margin-top: .85rem; }}
  strong {{ color: #176c62; font-size: 1.55rem; font-variant-numeric: tabular-nums; }}
  ul {{ padding-left: 1.6rem; }}
  a {{ color: #11665d; }}
  @media print {{ body {{ background: white; }} main {{ padding: 0; }} }}
</style></head>
<body><main>{content}</main></body></html>"""
