"""
AivisHub API との通信を行うクライアントと、API スキーマを表現する Pydantic モデルを提供するモジュール。
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx2 as httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from voicevox_engine.logging import logger
from voicevox_engine.utility.path_utility import ensure_directory_exists, get_save_dir
from voicevox_engine.utility.user_agent_utility import (
    AivisSpeechRuntimeEnvironment,
    generate_user_agent,
)


class UserResponse(BaseModel):
    """
    ユーザー情報のレスポンスモデル。
    """

    handle: str
    name: str
    description: str
    icon_url: str
    account_type: str
    account_status: str
    social_links: list[dict[str, Any]]


class AivmModelResponse(BaseModel):
    """
    音声合成モデル情報のレスポンスモデル。
    """

    aivm_model_uuid: uuid.UUID
    user: UserResponse
    name: str
    description: str
    detailed_description: str
    category: str
    voice_timbre: str
    visibility: str
    is_tag_locked: bool
    total_download_count: int
    model_files: list[AivmModelFile]
    tags: list[AivmModelTag]
    like_count: int
    is_liked: bool
    speakers: list[AivmModelSpeaker]
    created_at: str
    updated_at: str

    model_config = ConfigDict(protected_namespaces=())


class AivmModelFile(BaseModel):
    """
    音声合成モデルのファイル情報。
    """

    aivm_model_uuid: uuid.UUID
    manifest_version: str
    name: str
    description: str
    creators: list[str]
    license_type: str
    license_text: str | None
    model_type: str
    model_architecture: str
    model_format: str
    training_epochs: int | None
    training_steps: int | None
    version: str
    file_size: int
    checksum: str
    download_count: int
    created_at: str
    updated_at: str

    model_config = ConfigDict(protected_namespaces=())


class AivmModelTag(BaseModel):
    """
    音声合成モデルのタグ。
    """

    name: str


class AivmModelSpeaker(BaseModel):
    """
    音声合成モデルの話者情報。
    """

    aivm_speaker_uuid: uuid.UUID
    name: str
    icon_url: str
    supported_languages: list[str]
    local_id: int
    styles: list[AivmModelSpeakerStyle]


class AivmModelSpeakerStyle(BaseModel):
    """
    音声合成モデルの話者スタイル情報。
    """

    name: str
    icon_url: str | None
    local_id: int
    voice_samples: list[AivmModelVoiceSample]


class AivmModelVoiceSample(BaseModel):
    """
    音声サンプル情報。
    """

    audio_url: str
    transcript: str


class AivisSpeechDefaultModelsResponse(BaseModel):
    """
    AivisSpeech Engine が起動時に自動的にインストールする音声合成モデルの一覧を表すレスポンスモデル。
    """

    aivm_models: Annotated[
        list[AivisSpeechDefaultModelProperty],
        Field(
            description="AivisSpeech Engine が起動時に自動的にインストールすべき音声合成モデルの一覧",
            min_length=0,
        ),
    ]


class AivisSpeechDefaultModelProperty(BaseModel):
    """
    AivisSpeech Engine が起動時に自動的にインストールする音声合成モデルの情報。
    """

    model_uuid: Annotated[uuid.UUID, Field(description="音声合成モデルの UUID")]
    latest_version: Annotated[str, Field(description="音声合成モデルの最新バージョン")]

    model_config = ConfigDict(protected_namespaces=())


class AivisSpeechForcedRemovalRulesResponse(BaseModel):
    """
    AivisSpeech Engine が適用すべき強制削除ルールの一覧を表すレスポンスモデル。
    """

    rules: Annotated[
        list[AivisSpeechForcedRemovalRule],
        Field(
            description="""
                強制削除対象の音声合成モデルの UUID とバージョン条件の組み合わせ。
                ルールは上から順に評価され、条件を満たした時点で音声合成モデルを削除する実装を想定している。
            """.strip().replace("\n", "<br>"),
            min_length=0,
        ),
    ]


class AivisSpeechForcedRemovalRule(BaseModel):
    """
    AivisSpeech Engine で強制的に削除すべき音声合成モデルのバージョン条件。
    """

    model_uuid: Annotated[
        uuid.UUID, Field(description="強制削除対象の音声合成モデルの UUID")
    ]
    version_specifiers: Annotated[
        list[str] | None,
        Field(
            description="""
                リスト内の条件式をカンマ区切りで連結し、Semver ライブラリの `match` 関数に渡して評価する。
                すべての条件を満たした場合に強制削除対象と判断する。
                例: `['>=1.1.0', '<2.0.0', '!=1.5.*']`
                全バージョンが対象の場合は `null` が指定される。
            """.strip().replace("\n", "<br>"),
        ),
    ] = None

    model_config = ConfigDict(protected_namespaces=())


class AivisSpeechEventRequest(BaseModel):
    """
    AivisSpeech Engine が任意のイベントを送信する際のリクエストボディ。
    """

    installation_uuid: Annotated[uuid.UUID, Field(description="インストール UUID")]
    event_type: Annotated[
        Literal["Startup", "StartupFailed", "Heartbeat", "Shutdown"],
        Field(description="イベントタイプ"),
    ]
    runtime_environment: Annotated[
        AivisSpeechRuntimeEnvironment,
        Field(description="イベント発生時点の実行環境情報"),
    ]
    stack_trace: Annotated[
        str | None,
        Field(description="イベントに紐づくスタックトレース (起動失敗時のみ)"),
    ] = None
    session_uuid: Annotated[
        uuid.UUID | None,
        Field(description="プロセス起動ごとに発行されるセッション UUID"),
    ] = None
    uptime_seconds: Annotated[
        int | None,
        Field(description="プロセス起動からの経過秒数", ge=0),
    ] = None
    synthesis_count: Annotated[
        int | None,
        Field(description="この起動セッション内での累計音声合成回数", ge=0),
    ] = None


class AivisHubClient:
    """
    AivisHub API へのアクセスを集約し、HTTP 通信の詳細を隠蔽するクライアント。
    """

    # API ベース URL
    BASE_URL = "https://api.aivis-project.com/v1"

    def __init__(
        self,
        installation_uuid_path: Path | None = None,
    ) -> None:
        """
        AivisHubClient を初期化する。

        Parameters
        ----------
        installation_uuid_path : Path | None
            インストール UUID の保存先パス。
            None の場合は get_save_dir() / "installation_uuid.dat" が使われる。
        """

        if installation_uuid_path is not None:
            self._installation_uuid_path = installation_uuid_path
        else:
            self._installation_uuid_path = get_save_dir() / "installation_uuid.dat"

    def _request(
        self,
        method: str,
        path: str,
        request_body: BaseModel | None = None,
        timeout: httpx.Timeout | None = None,
    ) -> httpx.Response:
        """
        共通の HTTP リクエスト処理を行う。

        Parameters
        ----------
        method : str
            HTTP メソッド（例: "GET", "POST"）
        path : str
            API パス（例: "/aivm-models/{uuid}"）
        request_body : BaseModel | None
            リクエストボディ（デフォルト: None）
        timeout : httpx.Timeout | None
            リクエストのタイムアウト設定（デフォルト: 接続 10 秒 / 読み取り 30 秒）

        Returns
        -------
        httpx.Response
            HTTP レスポンスオブジェクト

        Raises
        ------
        httpx.HTTPError
            HTTP リクエストに失敗した場合
        """

        return httpx.request(
            method=method,
            url=f"{self.BASE_URL}/{path.lstrip('/')}",
            # 環境情報から生成したユーザーエージェントを設定
            headers={"User-Agent": generate_user_agent()},
            # リクエストボディが指定されていればシリアライズ化して設定
            json=(
                request_body.model_dump(mode="json")
                if request_body is not None
                else None
            ),
            # API が死んでる時に接続を待ち続けないようにタイムアウトを設定
            # 接続タイムアウト: 10秒 / 読み取りタイムアウト: 30秒
            timeout=(
                timeout if timeout is not None else httpx.Timeout(10.0, read=30.0)
            ),
            # リダイレクトを追跡する
            follow_redirects=True,
        )

    def fetch_default_models(self) -> list[AivisSpeechDefaultModelProperty]:
        """
        AivisSpeech Engine が起動時に自動的にインストールする音声合成モデルの一覧を取得する。
        ネットワークエラーなどで取得できなかった場合、フォールバックとしてハードコードされた値が返される。

        Returns
        -------
        list[AivisSpeechDefaultModelProperty]
            AivisSpeech Engine が起動時に自動的にインストールする音声合成モデルの一覧
        """

        # プリインストール対象の音声合成モデルの定義
        ## 何らかの理由で AivisHub API から情報が取得できなかった場合にフォールバックとして利用する
        ## 通常は AivisHub API から取得した最新の情報を優先する
        DEFAULT_MODEL_PROPERTIES: list[AivisSpeechDefaultModelProperty] = [
            AivisSpeechDefaultModelProperty(
                model_uuid=uuid.UUID("22e8ed77-94fe-4ef2-871f-a86f94e9a579"),
                latest_version="1.1.0",
            ),
            AivisSpeechDefaultModelProperty(
                model_uuid=uuid.UUID("a59cb814-0083-4369-8542-f51a29e72af7"),
                latest_version="1.2.0",
            ),
        ]

        try:
            response = self._request(
                method="GET",
                path="/aivisspeech/default-models",
            )
            response.raise_for_status()
            return AivisSpeechDefaultModelsResponse.model_validate(
                response.json()
            ).aivm_models
        except ValidationError as ex:
            logger.warning(
                "[AivisHubClient] Failed to parse default models.",
                exc_info=ex,
            )
            return DEFAULT_MODEL_PROPERTIES.copy()
        except httpx.HTTPStatusError as ex:
            logger.warning(
                f"[AivisHubClient] Failed to fetch default models from AivisHub. (HTTP Error: {ex.response.status_code})",
                exc_info=ex,
            )
            return DEFAULT_MODEL_PROPERTIES.copy()
        except httpx.TimeoutException as ex:
            logger.warning(
                "[AivisHubClient] Timeout while fetching default models from AivisHub.",
                exc_info=ex,
            )
            return DEFAULT_MODEL_PROPERTIES.copy()
        except httpx.HTTPError as ex:
            logger.warning(
                f"[AivisHubClient] Failed to fetch default models from AivisHub. ({type(ex).__name__}: {ex})",
                exc_info=ex,
            )
            return DEFAULT_MODEL_PROPERTIES.copy()

    def fetch_forced_removal_rules(self) -> list[AivisSpeechForcedRemovalRule]:
        """
        AivisSpeech Engine が強制削除対象とする音声合成モデルとバージョン条件のルールの一覧を取得する。
        ネットワークエラーなどで取得できなかった場合、フォールバックとしてハードコードされた値が返される。

        Returns
        -------
        list[AivisSpeechForcedRemovalRule]
            AivisSpeech Engine で強制的に削除すべき音声合成モデルのバージョン条件
        """

        # 音声合成モデルの強制削除ルールの定義
        ## 何らかの理由で AivisHub API から情報が取得できなかった場合にフォールバックとして利用する
        ## 通常は AivisHub API から取得した最新の情報を優先する
        FORCED_REMOVAL_RULES: list[AivisSpeechForcedRemovalRule] = [
            AivisSpeechForcedRemovalRule(
                model_uuid=uuid.UUID("a59cb814-0083-4369-8542-f51a29e72af7"),
                version_specifiers=["<1.1.0"],
            ),
            AivisSpeechForcedRemovalRule(
                model_uuid=uuid.UUID("1e5ae2f1-b3bc-4d90-b618-d891a3d7383b"),
                version_specifiers=None,
            ),
            AivisSpeechForcedRemovalRule(
                model_uuid=uuid.UUID("4cf3e1d8-5583-41a9-a554-b2d2cda2c569"),
                version_specifiers=None,
            ),
        ]

        try:
            response = self._request(
                method="GET",
                path="/aivisspeech/forced-removal-rules",
            )
            response.raise_for_status()
            return AivisSpeechForcedRemovalRulesResponse.model_validate(
                response.json()
            ).rules
        except ValidationError as ex:
            logger.warning(
                "[AivisHubClient] Failed to parse forced removal rules.",
                exc_info=ex,
            )
            return FORCED_REMOVAL_RULES.copy()
        except httpx.HTTPStatusError as ex:
            logger.warning(
                f"[AivisHubClient] Failed to fetch forced removal rules from AivisHub. (HTTP Error: {ex.response.status_code})",
                exc_info=ex,
            )
            return FORCED_REMOVAL_RULES.copy()
        except httpx.TimeoutException as ex:
            logger.warning(
                "[AivisHubClient] Timeout while fetching forced removal rules from AivisHub.",
                exc_info=ex,
            )
            return FORCED_REMOVAL_RULES.copy()
        except httpx.HTTPError as ex:
            logger.warning(
                f"[AivisHubClient] Failed to fetch forced removal rules from AivisHub. ({type(ex).__name__}: {ex})",
                exc_info=ex,
            )
            return FORCED_REMOVAL_RULES.copy()

    async def fetch_model_detail(
        self,
        aivm_model_uuid: uuid.UUID,
    ) -> AivmModelResponse | None:
        """
        指定された音声合成モデルの詳細情報を取得する。
        呼び出し元関数が非同期関数であるため、このメソッドのみ非同期関数として実装している。

        Parameters
        ----------
        aivm_model_uuid : uuid.UUID
            音声合成モデルの UUID

        Returns
        -------
        AivmModelResponse | None
            音声合成モデルの詳細情報。取得に失敗した場合やモデルが存在しない場合は None
        """

        # API リクエストを送信
        try:
            async with httpx.AsyncClient() as client:
                response = await client.request(
                    method="GET",
                    url=f"{self.BASE_URL}/aivm-models/{aivm_model_uuid}",
                    # 環境情報から生成したユーザーエージェントを設定
                    headers={"User-Agent": generate_user_agent()},
                    # API が死んでる時に接続を待ち続けないようにタイムアウトを設定
                    # 接続タイムアウト: 10秒 / 読み取りタイムアウト: 30秒
                    timeout=httpx.Timeout(10.0, read=30.0),
                    # リダイレクトを追跡する
                    follow_redirects=True,
                )
            if response.status_code == 404:
                # 404 の場合は単に当該モデルが AivisHub に公開されていないだけなので、エラーは出さずに None を返す
                return None
            response.raise_for_status()
            return AivmModelResponse.model_validate(response.json())
        except ValidationError as ex:
            logger.warning(
                "[AivisHubClient] Failed to parse model detail.",
                exc_info=ex,
            )
            return None
        except httpx.HTTPStatusError as ex:
            logger.warning(
                f"[AivisHubClient] Failed to fetch model detail from AivisHub. (HTTP Error: {ex.response.status_code})",
                exc_info=ex,
            )
            return None
        except httpx.TimeoutException as ex:
            logger.warning(
                "[AivisHubClient] Timeout while fetching model detail from AivisHub.",
                exc_info=ex,
            )
            return None
        except httpx.HTTPError as ex:
            logger.warning(
                f"[AivisHubClient] Failed to fetch model detail from AivisHub. ({type(ex).__name__}: {ex})",
                exc_info=ex,
            )
            return None

    def _ensure_installation_uuid(self) -> uuid.UUID:
        """
        installation_uuid.dat を読み込み、存在しなければ新しく生成して保存する。

        Returns
        -------
        uuid.UUID
            インストール UUID

        Raises
        ------
        OSError
            installation_uuid.dat の保存に失敗した場合
        """

        # インストール UUID を保存するファイルが存在するか確認
        if self._installation_uuid_path.exists():
            try:
                # 正常に読み込めればそれをそのまま返す
                content = self._installation_uuid_path.read_text(
                    encoding="utf-8"
                ).strip()
                parsed = uuid.UUID(content)
                return parsed
            except (ValueError, OSError) as ex:
                # インストール UUID が正常に書き込まれていない場合はしょうがないので新しく生成
                logger.warning(
                    "[AivisHubClient] Invalid installation UUID detected. Regenerating.",
                    exc_info=ex,
                )

        # 新しいインストール UUID を生成
        installation_uuid = uuid.uuid4()

        # インストール UUID をファイルに保存
        try:
            ensure_directory_exists(get_save_dir(), create_parents=True)
            self._installation_uuid_path.write_text(
                str(installation_uuid), encoding="utf-8"
            )
        except OSError as ex:
            logger.error(
                "[AivisHubClient] Failed to persist installation UUID.", exc_info=ex
            )
            raise ex
        return installation_uuid

    def send_event(
        self,
        *,
        event_type: Literal["Startup", "StartupFailed", "Heartbeat", "Shutdown"],
        runtime_environment: AivisSpeechRuntimeEnvironment,
        stack_trace: str | None = None,
        session_uuid: uuid.UUID | None = None,
        uptime_seconds: int | None = None,
        synthesis_count: int | None = None,
        timeout: httpx.Timeout | None = None,
    ) -> None:
        """
        AivisSpeech Engine のライフサイクルイベントを記録する。
        イベント送信に失敗しても処理継続できるよう、例外を発生させずにログのみ出力する。

        Parameters
        ----------
        event_type : Literal["Startup", "StartupFailed", "Heartbeat", "Shutdown"]
            イベントタイプ
        runtime_environment : AivisSpeechRuntimeEnvironment
            実行環境情報
        stack_trace : str | None
            スタックトレース（起動失敗時のみ、デフォルト: None）
        session_uuid : uuid.UUID | None
            プロセス起動ごとに発行されるセッション UUID
        uptime_seconds : int | None
            プロセス起動からの経過秒数
        synthesis_count : int | None
            この起動セッション内での累計音声合成回数
        timeout : httpx.Timeout | None
            送信時のタイムアウト設定（デフォルト: None で既定タイムアウトを使用）
        """

        # ファイル保存先ディレクトリ内にある installation_uuid.dat を読み込み、存在しなければ新しく生成して保存
        try:
            installation_uuid = self._ensure_installation_uuid()
        except Exception as ex:
            logger.warning(
                f"[AivisHubClient] Failed to resolve installation UUID. ({type(ex).__name__}: {ex})",
                exc_info=ex,
            )
            return

        # イベントを送信
        try:
            response = self._request(
                method="POST",
                path="/aivisspeech/events",
                request_body=AivisSpeechEventRequest(
                    installation_uuid=installation_uuid,
                    event_type=event_type,
                    runtime_environment=runtime_environment,
                    stack_trace=stack_trace,
                    session_uuid=session_uuid,
                    uptime_seconds=uptime_seconds,
                    synthesis_count=synthesis_count,
                ),
                timeout=timeout,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as ex:
            logger.warning(
                f"[AivisHubClient] Failed to send event to AivisHub. (HTTP Error: {ex.response.status_code})",
                exc_info=ex,
            )
        except httpx.TimeoutException as ex:
            logger.warning(
                "[AivisHubClient] Timeout while sending event to AivisHub.",
                exc_info=ex,
            )
        except Exception as ex:
            logger.warning(
                f"[AivisHubClient] Failed to send event to AivisHub. ({type(ex).__name__}: {ex})",
                exc_info=ex,
            )


class AivisSpeechEventSession:
    """
    1 回のプロセス起動から終了までのイベント送信 (Startup / StartupFailed / Heartbeat / Shutdown) を管理する。
    """

    # Heartbeat イベントの既定の送信間隔 (秒)
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 3600.0

    # Startup / Heartbeat イベント送信時のタイムアウト設定 (接続・読み取りとも 2 秒)
    ## ネットワーク不調時にバックグラウンドスレッドが長時間滞留するのを抑えるため、通常の API 通信より短く設定している
    HEARTBEAT_TIMEOUT_SECONDS = 2.0
    HEARTBEAT_TIMEOUT = httpx.Timeout(
        HEARTBEAT_TIMEOUT_SECONDS, read=HEARTBEAT_TIMEOUT_SECONDS
    )

    # Shutdown イベント送信時に先行する Startup / Heartbeat イベントの送信完了を待つ上限時間 (秒)
    SHUTDOWN_HEARTBEAT_WAIT_SECONDS = 1.0

    # Shutdown イベント送信時のタイムアウト設定 (接続・読み取りとも 2 秒)
    ## プロセス終了時の待ち時間を短く保つため、短いタイムアウトにしている
    SHUTDOWN_TIMEOUT = httpx.Timeout(2.0, read=2.0)

    def __init__(
        self,
        aivishub_client: AivisHubClient,
        runtime_environment: AivisSpeechRuntimeEnvironment,
        *,
        heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
        session_uuid: uuid.UUID | None = None,
    ) -> None:
        """
        AivisSpeechEventSession を初期化する。

        Args:
            aivishub_client (AivisHubClient): イベント送信に利用する AivisHub API クライアント
            runtime_environment (AivisSpeechRuntimeEnvironment): 起動時に収集した実行環境情報
            heartbeat_interval_seconds (float): Heartbeat イベントの送信間隔 (秒、既定: 3600 秒 = 1 時間)
            session_uuid (uuid.UUID | None): セッション UUID (未指定時は新規生成)
        """

        # イベント送信に利用するクライアントと実行環境情報、セッション固有の識別子を保持
        self._aivishub_client = aivishub_client
        self._runtime_environment = runtime_environment
        self._heartbeat_interval_seconds = heartbeat_interval_seconds
        self.session_uuid: uuid.UUID = (
            session_uuid if session_uuid is not None else uuid.uuid4()
        )

        # 稼働時間の計測起点として、システム時刻の変更に影響されない単調増加クロックを記録
        self._started_at: float = time.monotonic()

        # バックグラウンドスレッドの停止通知と、Startup / Heartbeat / Shutdown イベント間の排他制御に使う同期オブジェクトを初期化
        ## _send_lock はイベント送信の順序を直列化するために使い、_shutdown_lock は Shutdown の 1 回限りの送信判定に使う
        self._stop_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._send_lock = threading.Lock()
        self._shutdown_lock = threading.Lock()

        # Startup / Shutdown イベントの送信済み状態を管理
        ## 待ち受け開始後のセッションでのみ Shutdown イベントを 1 回送信できるようにする
        self._startup_sent = False
        self._shutdown_sent = False

    @property
    def has_started(self) -> bool:
        """
        Startup イベントを送信済み (待ち受け開始後) かどうかを返す。

        Returns
        -------
            bool: Startup イベントを送信済みの場合は True
        """

        return self._startup_sent

    def get_uptime_seconds(self) -> int:
        """
        プロセス起動からの経過秒数を整数で返す。

        Returns
        -------
            int: 経過秒数 (0 以上)
        """

        return max(0, int(time.monotonic() - self._started_at))

    def send_startup(self) -> None:
        """
        Startup イベントを送信する。
        """

        # 待ち受け開始に到達したことを先に記録し、後続の終了処理が Shutdown イベントを送信できる状態にする
        self._startup_sent = True

        # 送信ロックを取得することで、Shutdown イベント未送信時のみ Startup イベントを送信する
        with self._send_lock:
            if self._shutdown_sent is True:
                return
            self._aivishub_client.send_event(
                event_type="Startup",
                runtime_environment=self._runtime_environment,
                session_uuid=self.session_uuid,
                uptime_seconds=0,
                synthesis_count=0,
                timeout=self.HEARTBEAT_TIMEOUT,
            )

    def start_in_background(self, get_synthesis_count: Callable[[], int]) -> None:
        """
        バックグラウンドスレッドで Startup イベントの送信と Heartbeat イベントの定期送信を順に実行する。
        ASGI サーバーのイベントループを同期 HTTP 通信でブロックしないよう、待ち受け開始直後から呼ぶ。

        Args:
            get_synthesis_count (Callable[[], int]): 現在の累計音声合成回数を返すコールバック
        """

        # すでにバックグラウンドスレッドが稼働中であれば二重起動をスキップ
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            return

        # 待ち受け開始済みとして記録し、停止フラグを解除してからバックグラウンドスレッドを起動する
        self._startup_sent = True
        self._stop_event.clear()

        def _run() -> None:
            # まず Startup イベントを送信し、その後は停止通知が届くまで一定間隔ごとに Heartbeat イベントを送信する
            self.send_startup()
            while not self._stop_event.wait(self._heartbeat_interval_seconds):
                # 送信ロックを取得することで、Shutdown イベント未送信時のみ Heartbeat イベントを送信する
                with self._send_lock:
                    if self._stop_event.is_set() or self._shutdown_sent is True:
                        return
                    self._aivishub_client.send_event(
                        event_type="Heartbeat",
                        runtime_environment=self._runtime_environment,
                        session_uuid=self.session_uuid,
                        uptime_seconds=self.get_uptime_seconds(),
                        synthesis_count=get_synthesis_count(),
                        timeout=self.HEARTBEAT_TIMEOUT,
                    )

        # 異常終了時などにプロセス終了を待たせないよう、デーモンスレッドとして起動する
        self._heartbeat_thread = threading.Thread(
            target=_run,
            name="aivisspeech-event-session",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def send_startup_failed(self, stack_trace: str) -> None:
        """
        StartupFailed イベントを送信する。

        Args:
            stack_trace (str): 起動失敗時のスタックトレース文字列
        """

        # 起動失敗時のスタックトレースと、その時点までの経過秒数を添えて StartupFailed イベントを送信する
        self._aivishub_client.send_event(
            event_type="StartupFailed",
            runtime_environment=self._runtime_environment,
            stack_trace=stack_trace,
            session_uuid=self.session_uuid,
            uptime_seconds=self.get_uptime_seconds(),
            synthesis_count=0,
        )

    def start_heartbeat(self, get_synthesis_count: Callable[[], int]) -> None:
        """
        一定間隔ごとに Heartbeat イベントを送信するバックグラウンドスレッドを開始する。

        Args:
            get_synthesis_count (Callable[[], int]): 現在の累計音声合成回数を返すコールバック
        """

        # すでに Heartbeat スレッドが稼働中であれば二重起動をスキップ
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            return

        # 停止フラグを解除して、一定間隔ごとに Heartbeat イベントを送信するスレッドを起動する
        self._stop_event.clear()

        def _run() -> None:
            # 停止通知が届くまで待機し、送信直前にロックを取得して Shutdown イベント未送信時のみ Heartbeat イベントを送信する
            while not self._stop_event.wait(self._heartbeat_interval_seconds):
                with self._send_lock:
                    if self._stop_event.is_set() or self._shutdown_sent is True:
                        return
                    self._aivishub_client.send_event(
                        event_type="Heartbeat",
                        runtime_environment=self._runtime_environment,
                        session_uuid=self.session_uuid,
                        uptime_seconds=self.get_uptime_seconds(),
                        synthesis_count=get_synthesis_count(),
                        timeout=self.HEARTBEAT_TIMEOUT,
                    )

        # 異常終了時などにプロセス終了を待たせないよう、デーモンスレッドとして起動する
        self._heartbeat_thread = threading.Thread(
            target=_run,
            name="aivisspeech-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def stop_heartbeat(self, timeout: float | None = None) -> None:
        """
        Heartbeat 送信用のバックグラウンドスレッドへ停止を通知する。

        Args:
            timeout (float | None): スレッドの終了を待つ上限時間 (秒、未指定時は SHUTDOWN_HEARTBEAT_WAIT_SECONDS)
        """

        # 待機中のバックグラウンドスレッドへ停止を通知する
        self._stop_event.set()
        wait_timeout = (
            self.SHUTDOWN_HEARTBEAT_WAIT_SECONDS if timeout is None else timeout
        )

        # スレッドが稼働中であれば、指定された上限時間内だけ終了を待機する
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=wait_timeout)

    def send_shutdown(self, get_synthesis_count: Callable[[], int]) -> None:
        """
        Heartbeat スレッドへ停止を通知し、Startup イベントを送信済みのセッションに限り Shutdown イベントを 1 回だけ送信する。

        Args:
            get_synthesis_count (Callable[[], int]): 現在の累計音声合成回数を返すコールバック
        """

        # まず Heartbeat スレッドへ停止を通知し、以降の定期送信を止める
        self._stop_event.set()

        # Startup イベントを送信済みかつ Shutdown イベント未送信のセッションに限り、1 回だけ送信権を確保する
        ## ポート競合などで待ち受け開始前に終了したケースや、複数経路からの重複呼び出しではそのまま抜ける
        with self._shutdown_lock:
            if self._startup_sent is False or self._shutdown_sent is True:
                return
            self._shutdown_sent = True

        # 先行する Startup / Heartbeat イベントの送信完了を上限時間内で待機し、
        # ロックを取得できた場合のみ Shutdown イベントを送信することで、イベントの順序を保ちつつ終了時の待ち時間を抑える
        acquired = self._send_lock.acquire(timeout=self.SHUTDOWN_HEARTBEAT_WAIT_SECONDS)
        if not acquired:
            logger.debug(
                "Skipped sending Shutdown event because previous event request did not finish in time."
            )
            return

        # Shutdown イベントを送信し、完了後に必ず送信ロックを解放する
        try:
            self._aivishub_client.send_event(
                event_type="Shutdown",
                runtime_environment=self._runtime_environment,
                session_uuid=self.session_uuid,
                uptime_seconds=self.get_uptime_seconds(),
                synthesis_count=get_synthesis_count(),
                timeout=self.SHUTDOWN_TIMEOUT,
            )
        finally:
            self._send_lock.release()
