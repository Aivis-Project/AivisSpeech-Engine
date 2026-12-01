"""AivmManager のテスト。"""

import logging
import time
from types import SimpleNamespace
from typing import Any, BinaryIO, cast

import httpx2 as httpx
import pytest
import sentry_sdk
from fastapi import HTTPException
from sentry_sdk.envelope import Envelope
from sentry_sdk.integrations.logging import LoggingIntegration
from sentry_sdk.transport import Transport

from voicevox_engine.aivm_manager import AivmManager
from voicevox_engine.utility.aivishub_client import AivisHubClient
from voicevox_engine.utility.sentry_utility import filter_sentry_event


class _RecordingSentryTransport(Transport):
    """テスト中に送信された Sentry イベントをメモリへ記録する Transport。"""

    def __init__(self) -> None:
        self.event_payloads: list[bytes] = []

    def capture_envelope(self, envelope: Envelope) -> None:
        """送信対象のイベントペイロードだけを記録する。"""

        for item in envelope:
            if item.headers.get("type") == "event":
                self.event_payloads.append(item.get_bytes())


class _AivmManagerForUrlTest(AivmManager):
    """`install_model()` の呼び出しだけを記録するテスト用 AivmManager。"""

    def __init__(self) -> None:
        self._aivishub_client = cast(
            AivisHubClient,
            SimpleNamespace(BASE_URL="https://api.aivis-project.com/v1"),
        )
        self.installed_payloads: list[bytes] = []

    def install_model(self, file: BinaryIO) -> None:
        """渡された AIVMX のバイト列だけを記録する。"""

        self.installed_payloads.append(file.read())


def _create_aivm_manager_for_url_test() -> tuple[AivmManager, list[bytes]]:
    """
    `install_model_from_url()` の URL 検証をテストするための最小構成 AivmManager を生成する。

    Returns
    -------
    tuple[AivmManager, list[bytes]]
        テスト用 AivmManager と、`install_model()` に渡されたバイト列の記録リスト。
    """

    manager = _AivmManagerForUrlTest()
    return manager, manager.installed_payloads


@pytest.mark.parametrize(
    "invalid_url",
    [
        "",
        "   \r\n  ",
        "https://hub.aivis-project.com/aivm-models/5680ac39-43c9-487a-bc3e-018c0d29cc38\rhttps://example.com",
        "https://example.com/model.aivmx\nfoo",
        "https://example.com/model\t.aivmx",
        "ftp://example.com/model.aivmx",
        "aivmx://example.com/model.aivmx",
        "https://",
        "not-a-url",
        "http://example.com:abc/model.aivmx",
        "http://example.com:0/model.aivmx",
        "http://example.com:-1/model.aivmx",
        "http://example.com:65536/model.aivmx",
        "https://あ..example.com/model.aivmx",
        "https://exa mple.com/model.aivmx",
    ],
)
def test_install_model_from_url_rejects_invalid_urls_before_request(
    monkeypatch: pytest.MonkeyPatch,
    invalid_url: str,
) -> None:
    """空文字列・制御文字・未対応スキーム・不正な形式の URL を HTTP 通信前に 422 として拒否することを確認する。"""

    manager, _ = _create_aivm_manager_for_url_test()
    get_called = False

    def fake_get(*args: Any, **kwargs: Any) -> Any:
        nonlocal get_called
        get_called = True
        raise AssertionError("httpx.get should not be called for invalid URLs")

    monkeypatch.setattr(httpx, "get", fake_get)

    with pytest.raises(HTTPException) as exc_info:
        manager.install_model_from_url(invalid_url)

    assert exc_info.value.status_code == 422
    assert get_called is False


@pytest.mark.parametrize(
    "invalid_url",
    [
        "https://example.com/model.aivmx?foo=bar\rbad",
        "https://hub.aivis-project.com/aivm-models/not-a-uuid",
    ],
)
def test_install_model_from_url_invalid_url_logs_warning_without_sentry_event(
    caplog: pytest.LogCaptureFixture,
    invalid_url: str,
) -> None:
    """不正 URL の 422 拒否時にローカルデバッグ用の警告ログへ URL を記録しつつ、Sentry イベントは送信しないことを確認する。"""

    manager, _ = _create_aivm_manager_for_url_test()
    transport = _RecordingSentryTransport()
    client = sentry_sdk.Client(
        dsn="https://public@example.ingest.sentry.io/1",
        transport=transport,
        before_send=filter_sentry_event,
        integrations=[
            LoggingIntegration(
                level=logging.INFO,
                event_level=logging.ERROR,
            )
        ],
    )

    with sentry_sdk.new_scope() as scope:
        scope.set_client(client)
        with caplog.at_level(logging.WARNING, logger="uvicorn"):
            with pytest.raises(HTTPException) as exc_info:
                manager.install_model_from_url(invalid_url)

    assert exc_info.value.status_code == 422
    assert invalid_url in str(exc_info.value.detail)
    assert transport.event_payloads == []
    has_warning_with_url = False
    for record in caplog.records:
        if "https://" in record.getMessage() and record.levelno == logging.WARNING:
            has_warning_with_url = True
            break
    assert has_warning_with_url is True


def test_install_model_from_url_treats_redirect_unsupported_protocol_as_download_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """正常な HTTPS URL のリダイレクト先で UnsupportedProtocol が起きた場合、422 ではなくダウンロード失敗 (500) として扱うことを確認する。"""

    manager, _ = _create_aivm_manager_for_url_test()
    call_count = 0

    def fake_get(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        raise httpx.UnsupportedProtocol(
            "Request URL has an unsupported protocol 'ftp://'."
        )

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    with pytest.raises(HTTPException) as exc_info:
        manager.install_model_from_url("https://example.com/model.aivmx")

    assert exc_info.value.status_code == 500
    assert call_count == 3


def test_install_model_from_url_trims_surrounding_whitespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """前後に空白・改行が付いた有効な AivisHub URL をトリミングしてダウンロードできることを確認する。"""

    manager, installed_payloads = _create_aivm_manager_for_url_test()
    requested_urls: list[str] = []

    class FakeResponse:
        content = b"dummy-aivmx-bytes"

        def raise_for_status(self) -> None:
            return None

    def fake_get(url: str, *args: Any, **kwargs: Any) -> FakeResponse:
        requested_urls.append(url)
        return FakeResponse()

    monkeypatch.setattr(httpx, "get", fake_get)

    model_uuid = "5680ac39-43c9-487a-bc3e-018c0d29cc38"
    manager.install_model_from_url(
        f"  \nhttps://hub.aivis-project.com/aivm-models/{model_uuid}\r\n  "
    )

    assert requested_urls == [
        f"https://api.aivis-project.com/v1/aivm-models/{model_uuid}/download?model_type=AIVMX"
    ]
    assert installed_payloads == [b"dummy-aivmx-bytes"]
