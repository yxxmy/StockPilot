"""完整网页推荐入口：主线程预载统计库，再启动Streamlit。"""
import os
from pathlib import Path
import sys


def configure_industry_connection():
    # 只在本服务进程中直连同花顺行情，避免本机代理转发这些请求时超时。
    if os.environ.get("STOCKPILOT_THS_USE_PROXY") == "1":
        return
    import akshare as ak

    proxies = dict(ak.get_proxies() or {})
    for origin in ("http://q.10jqka.com.cn", "https://q.10jqka.com.cn", "https://d.10jqka.com.cn"):
        # requests 优先匹配带主机名的配置，空值表示使用直连。
        proxies.setdefault(origin, "")
    ak.set_proxies(proxies)


def main():
    configure_industry_connection()
    # Windows下首次在线程中载入原生依赖可能阻塞；这里不拟合、不读取密钥。
    import arch  # noqa:F401
    from streamlit.web import cli
    sys.argv=["streamlit","run",str(Path(__file__).resolve().with_name("streamlit_app.py")),*sys.argv[1:]]
    cli.main()


if __name__=="__main__":
    main()
