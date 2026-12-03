"""关注池行情使用腾讯证券快照，行业来自东方财富个股资料。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from math import isfinite
import re

import requests

from tools.market_hotspots import BEIJING
from tools.stock_data import ak


_EXCHANGES = {"sh": "上交所", "sz": "深交所", "bj": "北交所"}
_LISTINGS = (
    (("600", "601", "603", "605"), "sh", "主板"),
    (("688", "689"), "sh", "科创板"),
    (("000", "001", "002", "003"), "sz", "主板"),
    (("300", "301"), "sz", "创业板"),
    (("43", "44", "83", "87", "88", "92"), "bj", "北交所"),
)
QUOTE_FIELDS = {"zxj": "最新价（元）", "zdf": "涨跌幅（%）", "volume": "成交量（手）"}


def _listing(symbol):
    if re.fullmatch(r"[0-9]{6}", symbol):
        for prefixes, market, board in _LISTINGS:
            if symbol.startswith(prefixes):
                return market, board
    return None, None


def _number(text):
    try:
        value = float(text)
    except ValueError:
        return None
    return value if isfinite(value) else None


def watchlist_quotes(symbols):
    listings = {}
    for symbol in symbols:
        market, board = _listing(symbol)
        if market:
            listings[market + symbol] = board
    keys = list(listings)
    stamp = datetime.now(BEIJING).strftime("%Y-%m-%d %H:%M:%S")
    quotes = {}
    for offset in range(0, len(keys), 50):
        batch = keys[offset:offset + 50]
        try:
            response = requests.get("https://qt.gtimg.cn/q=" + ",".join(batch), timeout=(3, 6))
            response.raise_for_status()
        except requests.RequestException:
            continue
        response.encoding = "gbk"
        for code, payload in re.findall(r'v_((?:sh|sz|bj)[0-9]{6})="([^"]*)";', response.text):
            market, symbol = code[:2], code[2:]
            fields = payload.split("~")
            if code not in batch or len(fields) <= 36 or fields[2] != symbol:
                continue
            # 腾讯快照的成交量字段已经以手计量。
            price, change, volume = (_number(fields[index]) for index in (3, 32, 36))
            values = (price if price is not None and price > 0 else None, change,
                      volume if volume is not None and volume >= 0 else None)
            quotes[symbol] = {
                "交易所": _EXCHANGES[market], "板块": listings[code],
                "抓取时间": stamp if any(value is not None for value in values) else None,
                **dict(zip(QUOTE_FIELDS.values(), values)),
            }
    return quotes


def _clean_industry(industry):
    if isinstance(industry, str) and (label := industry.strip()) not in {"", "-", "--", "暂无", "未知"}:
        return label
    return None


def _company_industry(symbol):
    market, _ = _listing(symbol)
    if not market:
        return None
    response = requests.get(
        "https://emweb.securities.eastmoney.com/PC_HSF10/CompanySurvey/PageAjax",
        params={"code": market.upper() + symbol}, timeout=(3, 6),
    )
    response.raise_for_status()
    for row in response.json()["jbzl"]:
        if row["SECUCODE"] == f"{symbol}.{market.upper()}" and row["SECURITY_CODE"] == symbol:
            industry = _clean_industry(row.get("EM2016"))
            if industry:
                return _clean_industry(industry.rsplit("-", 1)[-1])
    return None


def _quote_profile_industry(symbol):
    rows = ak.stock_individual_info_em(symbol=symbol)
    if rows["item"].duplicated().any():
        return None
    profile = rows.set_index("item")["value"]
    if str(profile.get("股票代码")).strip() == symbol:
        return _clean_industry(profile.get("行业"))
    return None


def stock_industry(symbol):
    if not _listing(symbol)[0]:
        return None
    for lookup in (_company_industry, _quote_profile_industry):
        try:
            if industry := lookup(symbol):
                return industry
        except (requests.RequestException, TypeError, ValueError, KeyError, AttributeError):
            continue
    return None


def watchlist_industries(symbols):
    with ThreadPoolExecutor(max_workers=4) as workers:
        return {symbol: name for symbol, name in zip(symbols, workers.map(stock_industry, symbols)) if name}
