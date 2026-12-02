"""プロキシ設定に関する utility"""

import os

import httpx2 as httpx

from ..logging import logger

# httpx (urllib.request.getproxies()) が参照するプロキシの環境変数
_PROXY_ENVIRONMENT_VARIABLE_NAMES = (
    "ALL_PROXY",
    "all_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
)


def remove_invalid_proxy_environment_variables() -> list[str]:
    """
    httpx が解析できないプロキシの環境変数を取り除き、取り除いた環境変数名のリストを返す。

    httpx は環境変数のプロキシ設定をクライアントの生成時に解析するため、`ALL_PROXY=::1]` のような壊れた値や、
    socksio が同梱されていない SOCKS プロキシの指定があると、AivisHub API や Hugging Face Hub へのリクエストのたびに
    InvalidURL / ValueError / ImportError が発生し、エンジンが起動できなくなる。
    これらは HTTP 通信のエラーではなく利用者の環境設定の問題のため、起動時に 1 回だけ検証し、利用できない値はプロキシなしとして扱う。

    Returns
    -------
    list[str]
        取り除いた環境変数名のリスト
    """

    removed_names: list[str] = []
    for name in _PROXY_ENVIRONMENT_VARIABLE_NAMES:
        value = os.environ.get(name)
        if value is None or value.strip() == "":
            continue

        # httpx と同じく、スキームが省略されている場合は http:// を補って解釈する
        proxy_url = value if "://" in value else f"http://{value}"
        try:
            # trust_env=False にして、検証対象の値以外の環境変数の影響を受けないようにする
            httpx.Client(proxy=proxy_url, trust_env=False).close()
        except (httpx.InvalidURL, ValueError, ImportError) as ex:
            # プロキシの値や例外メッセージには認証情報を含む URL が入りうるため、環境変数名と例外の型だけを記録する
            logger.warning(
                f"Ignoring invalid proxy environment variable {name}. ({type(ex).__name__})"
            )
            del os.environ[name]
            removed_names.append(name)

    return removed_names
