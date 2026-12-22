"""aivishub_client.py のユニットテスト"""

import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest

from voicevox_engine.utility.aivishub_client import (
    AivisHubClient,
    AivisSpeechEventSession,
)
from voicevox_engine.utility.user_agent_utility import AivisSpeechRuntimeEnvironment


def _make_runtime_environment() -> AivisSpeechRuntimeEnvironment:
    """
    テスト用の AivisSpeechRuntimeEnvironment を生成する。

    Returns
    -------
        AivisSpeechRuntimeEnvironment: ダミーの実行環境情報
    """

    return AivisSpeechRuntimeEnvironment(
        engine_version="1.3.1",
        editor_version="1.3.0",
        is_ci=False,
        os_name="Windows",
        os_version="10.0.26100",
        distribution=None,
        kernel_version=None,
        is_docker=False,
        architecture="AMD64",
        cpu_name="Test CPU",
        gpu_names=["Test GPU"],
        total_memory_gb=16.0,
        available_memory_gb=8.0,
        inference_type="CPU",
    )


def test_event_session_sends_startup_heartbeat_and_shutdown_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup・Heartbeat・Shutdown の各イベントに同じ session_uuid と経過秒数・累計音声合成回数が含まれることを確認する。"""

    recorded_requests: list[dict[str, Any]] = []

    def fake_httpx_request(**kwargs: Any) -> httpx.Response:
        """
        送信されたリクエスト内容を記録して 204 レスポンスを返す。

        Args:
            **kwargs (Any): httpx.request() に渡される引数

        Returns
        -------
            httpx.Response: ステータスコード 204 の模擬レスポンス
        """
        recorded_requests.append(kwargs)
        return httpx.Response(
            status_code=204,
            request=httpx.Request(kwargs["method"], kwargs["url"]),
        )

    monkeypatch.setattr(httpx, "request", fake_httpx_request)

    client = AivisHubClient(installation_uuid_path=tmp_path / "installation_uuid.dat")
    runtime_env = _make_runtime_environment()
    fixed_session_uuid = uuid.uuid4()
    synthesis_count = 0

    session = AivisSpeechEventSession(
        aivishub_client=client,
        runtime_environment=runtime_env,
        heartbeat_interval_seconds=0.05,
        session_uuid=fixed_session_uuid,
    )

    session.send_startup()
    synthesis_count = 3
    session.start_heartbeat(lambda: synthesis_count)

    # Heartbeat が最低 1 回送信されるまで待機する
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and len(recorded_requests) < 2:
        time.sleep(0.02)

    synthesis_count = 5
    session.send_shutdown(lambda: synthesis_count)
    # 2 回目の send_shutdown() は重複送信をスキップする
    session.send_shutdown(lambda: synthesis_count)

    event_types = [req["json"]["event_type"] for req in recorded_requests]
    assert event_types[0] == "Startup"
    assert "Heartbeat" in event_types
    assert event_types[-1] == "Shutdown"
    assert event_types.count("Shutdown") == 1

    startup_body = recorded_requests[0]["json"]
    assert startup_body["session_uuid"] == str(fixed_session_uuid)
    assert startup_body["uptime_seconds"] == 0
    assert startup_body["synthesis_count"] == 0
    assert startup_body["runtime_environment"]["engine_version"] == "1.3.1"
    assert startup_body["runtime_environment"]["editor_version"] == "1.3.0"
    assert startup_body["runtime_environment"]["is_ci"] is False

    heartbeat_req = next(
        req for req in recorded_requests if req["json"]["event_type"] == "Heartbeat"
    )
    assert heartbeat_req["json"]["session_uuid"] == str(fixed_session_uuid)
    assert heartbeat_req["json"]["synthesis_count"] == 3
    assert heartbeat_req["json"]["uptime_seconds"] >= 0

    shutdown_req = recorded_requests[-1]
    assert shutdown_req["json"]["session_uuid"] == str(fixed_session_uuid)
    assert shutdown_req["json"]["synthesis_count"] == 5
    assert shutdown_req["json"]["uptime_seconds"] >= 0
    assert shutdown_req["timeout"] == AivisSpeechEventSession.SHUTDOWN_TIMEOUT


def test_event_session_sends_startup_failed_with_stack_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """StartupFailed イベントに session_uuid・stack_trace・経過秒数が含まれることを確認する。"""

    recorded_requests: list[dict[str, Any]] = []

    def fake_httpx_request(**kwargs: Any) -> httpx.Response:
        """
        送信されたリクエスト内容を記録して 204 レスポンスを返す。

        Args:
            **kwargs (Any): httpx.request() に渡される引数

        Returns
        -------
            httpx.Response: ステータスコード 204 の模擬レスポンス
        """
        recorded_requests.append(kwargs)
        return httpx.Response(
            status_code=204,
            request=httpx.Request(kwargs["method"], kwargs["url"]),
        )

    monkeypatch.setattr(httpx, "request", fake_httpx_request)

    client = AivisHubClient(installation_uuid_path=tmp_path / "installation_uuid.dat")
    session = AivisSpeechEventSession(
        aivishub_client=client,
        runtime_environment=_make_runtime_environment(),
    )
    session.send_startup_failed("Traceback (most recent call last): boom")

    assert len(recorded_requests) == 1
    body = recorded_requests[0]["json"]
    assert body["event_type"] == "StartupFailed"
    assert body["session_uuid"] == str(session.session_uuid)
    assert body["stack_trace"] == "Traceback (most recent call last): boom"
    assert body["synthesis_count"] == 0
    assert body["uptime_seconds"] >= 0


def test_event_session_skips_shutdown_before_startup_and_serializes_heartbeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup イベントの送信前には Shutdown イベントを送信せず、送信中の Heartbeat イベントが完了してから Shutdown イベントが送信されることを確認する。"""

    recorded_events: list[tuple[str, int]] = []
    heartbeat_started = threading.Event()

    def fake_httpx_request(**kwargs: Any) -> httpx.Response:
        """
        Heartbeat 送信を意図的に遅延させ、イベント種別と累計合成回数を記録して 204 を返す。

        Args:
            **kwargs (Any): httpx.request() に渡される引数

        Returns
        -------
            httpx.Response: ステータスコード 204 の模擬レスポンス
        """
        body = kwargs["json"]
        if body["event_type"] == "Heartbeat":
            heartbeat_started.set()
            # Heartbeat 送信中に Shutdown が呼ばれても順序が逆転しないことを検証するため遅延させる
            time.sleep(0.15)
        recorded_events.append((body["event_type"], body["synthesis_count"]))
        return httpx.Response(
            status_code=204,
            request=httpx.Request(kwargs["method"], kwargs["url"]),
        )

    monkeypatch.setattr(httpx, "request", fake_httpx_request)

    client = AivisHubClient(installation_uuid_path=tmp_path / "installation_uuid.dat")
    session = AivisSpeechEventSession(
        aivishub_client=client,
        runtime_environment=_make_runtime_environment(),
        heartbeat_interval_seconds=0.02,
    )

    # Startup イベントを送信する前に send_shutdown() が呼ばれても送信しない (ポート競合時などに誤って Shutdown を記録しないようにするため)
    session.send_shutdown(lambda: 0)
    assert recorded_events == []

    count = 8
    session.send_startup()
    session.start_heartbeat(lambda: count)
    # 固定時間の待機では、低速な環境で送信開始前に Shutdown が呼ばれてしまうため、Heartbeat の送信開始を待つ
    assert heartbeat_started.wait(timeout=10.0) is True
    count = 9
    session.send_shutdown(lambda: count)

    assert recorded_events[0] == ("Startup", 0)
    assert recorded_events[-1] == ("Shutdown", 9)
    heartbeat_indices = [
        i for i, (ev, _) in enumerate(recorded_events) if ev == "Heartbeat"
    ]
    assert len(heartbeat_indices) >= 1
    shutdown_index = len(recorded_events) - 1
    assert all(idx < shutdown_index for idx in heartbeat_indices)


def test_event_session_start_in_background_orders_startup_heartbeat_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """start_in_background() が Startup → Heartbeat → Shutdown の順で送信することを確認する。"""

    recorded_events: list[str] = []

    def fake_httpx_request(**kwargs: Any) -> httpx.Response:
        """
        送信されたイベント種別を記録して 204 レスポンスを返す。

        Args:
            **kwargs (Any): httpx.request() に渡される引数

        Returns
        -------
            httpx.Response: ステータスコード 204 の模擬レスポンス
        """
        recorded_events.append(kwargs["json"]["event_type"])
        return httpx.Response(
            status_code=204,
            request=httpx.Request(kwargs["method"], kwargs["url"]),
        )

    monkeypatch.setattr(httpx, "request", fake_httpx_request)

    client = AivisHubClient(installation_uuid_path=tmp_path / "installation_uuid.dat")
    session = AivisSpeechEventSession(
        aivishub_client=client,
        runtime_environment=_make_runtime_environment(),
        heartbeat_interval_seconds=0.03,
    )
    session.start_in_background(lambda: 2)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and recorded_events.count("Heartbeat") < 1:
        time.sleep(0.02)
    session.send_shutdown(lambda: 4)

    assert recorded_events[0] == "Startup"
    assert "Heartbeat" in recorded_events
    assert recorded_events[-1] == "Shutdown"
