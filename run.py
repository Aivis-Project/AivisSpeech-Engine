"""AivisSpeech Engine の実行"""

# truststore を適用し、HTTPS 通信時にシステムにインストールされた証明書ストアを使う
## 企業内 LAN など HTTPS プロキシが導入されている環境で、システムにインストールされた自己署名証明書を信頼するために必要
## requests からの HTTPS 通信には certifi が使われるため、HTTPS プロキシ導入環境では truststore を適用しない限り通信エラーが発生する
## また、一部の非常に古い社内用 HTTPS プロキシ / TLS 中継装置では RFC 5746 非対応の legacy renegotiation を要求するため、
## Python 3.11.5 以降に内蔵される OpenSSL 3.x 系では [SSL: UNSAFE_LEGACY_RENEGOTIATION_DISABLED] が発生することがある
## そのため truststore の SSLContext を inject 前に差し替え、SSL_OP_LEGACY_SERVER_CONNECT 相当のオプションを常に有効化する
## ref: https://github.com/psf/requests/issues/2966
## ref: https://truststore.readthedocs.io/en/latest/
## ref: https://docs.openssl.org/3.0/man3/SSL_CTX_set_options/
## ref: https://yamori-jp.blogspot.com/2022/09/python-ssl-unsafelegacyrenegotiationdis.html
# fmt: off
import ssl  # isort: skip
import truststore._api as truststore_api  # isort: skip
import truststore  # isort: skip
class _PatchedTrustStoreSSLContext(truststore.SSLContext):
    def __init__(self, protocol: int | None = None) -> None:
        super().__init__(protocol)  # type: ignore
        # TLS ハンドシェイク拒否を回避するため、SSL_OP_LEGACY_SERVER_CONNECT を常に有効化する
        self.options |= ssl.OP_LEGACY_SERVER_CONNECT
truststore.SSLContext = _PatchedTrustStoreSSLContext  # type: ignore
truststore_api.SSLContext = _PatchedTrustStoreSSLContext  # type: ignore
truststore.inject_into_ssl()
# fmt: on
# flake8: noqa: E402

import argparse
import gc
import multiprocessing
import os
import socket
import sys
import traceback
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass
from io import TextIOWrapper
from pathlib import Path
from typing import TextIO

import sentry_sdk
import uvicorn
from pydantic import TypeAdapter

from voicevox_engine import __version__
from voicevox_engine.aivm_manager import AivmManager
from voicevox_engine.app.application import generate_app
from voicevox_engine.cancellable_engine import CancellableEngine
from voicevox_engine.core.core_initializer import initialize_cores
from voicevox_engine.engine_manifest import load_manifest
from voicevox_engine.library.library_manager import LibraryManager
from voicevox_engine.logging import LOGGING_CONFIG, logger
from voicevox_engine.preset.preset_manager import PresetManager
from voicevox_engine.setting.model import CorsPolicyMode
from voicevox_engine.setting.setting_manager import USER_SETTING_PATH, SettingHandler
from voicevox_engine.tts_pipeline.song_engine import make_song_engines_from_cores
from voicevox_engine.tts_pipeline.tts_engine import TTSEngineManager
from voicevox_engine.user_dict.user_dict_manager import UserDictionary
from voicevox_engine.utility.aivishub_client import (
    AivisHubClient,
    AivisSpeechEventSession,
)
from voicevox_engine.utility.core_version_utility import MOCK_CORE_VERSION
from voicevox_engine.utility.path_utility import (
    engine_manifest_path,
    engine_root,
    get_save_dir,
)
from voicevox_engine.utility.proxy_utility import (
    remove_invalid_proxy_environment_variables,
)
from voicevox_engine.utility.sentry_utility import filter_sentry_event
from voicevox_engine.utility.user_agent_utility import collect_runtime_environment

# Uvicorn でバインドするアドレスを "localhost" にすることで IPv4 (127.0.0.1) と IPv6 ([::1]) の両方でリッスンできます.
# これは Uvicorn のドキュメントに記載されていない挙動です; 将来のアップデートにより動作しなくなる可能性があります.
# ref: https://github.com/VOICEVOX/voicevox_engine/pull/647#issuecomment-1540204653
_DEFAULT_HOST = "localhost"
_DEFAULT_PORT = 10101


def decide_boolean_from_env(env_name: str) -> bool:
    """
    環境変数からbool値を返す。

    * 環境変数が"1"ならTrueを返す
    * 環境変数が"0"か空白か存在しないならFalseを返す
    * それ以外はwarningを出してFalseを返す
    """
    env = os.getenv(env_name, default="")
    match env:
        case "1":
            return True
        case "" | "0":
            return False
        case _:
            msg = f"Invalid environment variable value: {env_name}={env}"
            warnings.warn(msg, stacklevel=1)
            return False


def decide_port_from_env(env_name: str) -> int | None:
    """
    環境変数からポート番号を返す。

    * 環境変数が0から65535の範囲の整数と解釈可能ならその数を返す
    * 環境変数が空白か存在しないならNoneを返す
    * それ以外はwarningを出してNoneを返す
    """
    env = os.getenv(env_name)
    if env is None or env == "":
        return None
    try:
        port = int(env)
        if 0 <= port <= 65535:
            return port
    except ValueError:
        pass
    msg = f"Invalid environment variable value: {env_name}={env}"
    warnings.warn(msg, stacklevel=1)
    return None


@dataclass(frozen=True)
class Envs:
    """環境変数の集合"""

    output_log_utf8: bool
    cpu_num_threads: str | None
    env_preset_path: str | None
    disable_mutable_api: bool
    host: str | None
    port: int | None
    use_gpu: bool


_env_adapter = TypeAdapter(Envs)


def read_environment_variables() -> Envs:
    """環境変数を読み込む。"""
    envs = Envs(
        output_log_utf8=decide_boolean_from_env("VV_OUTPUT_LOG_UTF8"),
        cpu_num_threads=os.getenv("VV_CPU_NUM_THREADS"),
        env_preset_path=os.getenv("VV_PRESET_FILE"),
        disable_mutable_api=decide_boolean_from_env("VV_DISABLE_MUTABLE_API"),
        host=os.getenv("VV_HOST"),
        port=decide_port_from_env("VV_PORT"),
        use_gpu=decide_boolean_from_env("VV_USE_GPU"),
    )
    return _env_adapter.validate_python(asdict(envs))


def set_output_log_utf8() -> None:
    """標準出力と標準エラー出力の出力形式を UTF-8 ベースに切り替える"""

    # NOTE: for 文で回せないため関数内関数で実装している
    def _prepare_utf8_stdio(stdio: TextIO) -> TextIO:
        """UTF-8 ベースの標準入出力インターフェイスを用意する"""
        CODEC = "utf-8"  # locale に依存せず UTF-8 コーデックを用いる
        ERR = "backslashreplace"  # 不正な形式のデータをバックスラッシュ付きのエスケープシーケンスに置換する

        # 既定の `TextIOWrapper` 入出力インターフェイスを UTF-8 へ再設定して返す
        if isinstance(stdio, TextIOWrapper):
            stdio.reconfigure(encoding=CODEC)
            return stdio
        else:
            # 既定インターフェイスのバッファを全て出力しきった上で UTF-8 設定の `TextIOWrapper` を生成して返す
            stdio.flush()
            try:
                return TextIOWrapper(stdio.buffer, encoding=CODEC, errors=ERR)
            except AttributeError:
                # バッファへのアクセスに失敗した場合、設定変更をおこなわず返す
                return stdio

    # NOTE:
    # `sys.std*` はコンソールがない環境だと `None` をとる (出典: https://docs.python.org/ja/3/library/sys.html#sys.__stdin__ )
    # これは Python インタープリタが標準入出力へ接続されていないことを意味するため、設定不要とみなす

    if sys.stdout is None:
        pass
    else:
        sys.stdout = _prepare_utf8_stdio(sys.stdout)

    if sys.stderr is None:
        pass
    else:
        sys.stderr = _prepare_utf8_stdio(sys.stderr)


def select_first_not_none[T](candidates: list[T | None]) -> T:
    """None でない最初の値を取り出す。全て None の場合はエラーを送出する。"""
    for candidate in candidates:
        if candidate is not None:
            return candidate
    raise RuntimeError("すべての候補値が None です")


def select_first_not_none_or_none[T](candidates: list[T | None]) -> T | None:
    """None でない最初の値を取り出そうとし、全て None の場合は None を返す。"""
    for candidate in candidates:
        if candidate is not None:
            return candidate
    return None


@dataclass(frozen=True)
class _CLIArgs:
    host: str | None
    port: int | None
    use_gpu: bool | None
    load_all_models: bool
    cpu_num_threads: int | None
    output_log_utf8: bool
    cors_policy_mode: CorsPolicyMode | None
    allow_origins: list[str] | None
    setting_file: Path
    preset_file: Path | None
    disable_mutable_api: bool
    disable_sentry: bool
    # 以下は極力 VOICEVOX ENGINE との差分を最小限にするための互換用
    # 対応する引数は AivisSpeech Engine では常に無効化されている
    voicevox_dir: Path | None = None  # 常に None
    voicelib_dirs: list[Path] | None = None  # 常に None
    runtime_dirs: list[Path] | None = None  # 常に None
    enable_mock: bool = True  # 常にモック版 VOICEVOX CORE を利用する
    enable_cancellable_synthesis: bool = False  # 常に False
    init_processes: int = 2  # 常に 2


_cli_args_adapter = TypeAdapter(_CLIArgs)


def read_cli_arguments(envs: Envs) -> _CLIArgs:
    """コマンドライン引数を読み込む。"""
    parser = argparse.ArgumentParser(
        description="AivisSpeech Engine: AI Voice Imitation System - Text to Speech Engine"
    )
    parser.add_argument(
        "--host",
        type=str,
        help="接続を受け付けるホストアドレスです。指定しない場合、代わりに環境変数 VV_HOST の値が使われます。",
    )
    parser.add_argument(
        "--port",
        type=int,
        help="接続を受け付けるポート番号です。指定しない場合、代わりに環境変数 VV_PORT の値が使われます。",
    )
    parser.add_argument(
        "--use_gpu",
        action=argparse.BooleanOptionalAction,
        help=(
            "GPUを使って音声合成するか設定します。指定しない場合、代わりに環境変数 VV_USE_GPU の値が使われます。"
            "VV_USE_GPU の値が1の場合はGPUを使用し、0または空文字、値がない場合は使用されません。"
        ),
    )
    # parser.add_argument(
    #     "--voicevox_dir",
    #     type=Path,
    #     default=None,
    #     help="VOICEVOXのディレクトリパスです。",
    # )
    # parser.add_argument(
    #     "--voicelib_dir",
    #     type=Path,
    #     default=None,
    #     action="append",
    #     help="VOICEVOX COREのディレクトリパスです。",
    # )
    # parser.add_argument(
    #     "--runtime_dir",
    #     type=Path,
    #     default=None,
    #     action="append",
    #     help="VOICEVOX COREで使用するライブラリのディレクトリパスです。",
    # )
    # parser.add_argument(
    #     "--enable_mock",
    #     action="store_true",
    #     help="VOICEVOX COREを使わずモックで音声合成を行います。",
    # )
    # parser.add_argument(
    #     "--enable_cancellable_synthesis",
    #     action="store_true",
    #     help="音声合成を途中でキャンセルできるようになります。",
    # )
    # parser.add_argument(
    #     "--init_processes",
    #     type=int,
    #     default=2,
    #     help="cancellable_synthesis機能の初期化時に生成するプロセス数です。",
    # )
    parser.add_argument(
        "--load_all_models",
        action="store_true",
        help="起動時に全ての音声合成モデルを読み込みます。",
    )

    # 引数へcpu_num_threadsの指定がなければ、環境変数をロールします。
    # 環境変数にもない場合は、Noneのままとします。
    # VV_CPU_NUM_THREADSが空文字列でなく数値でもない場合、エラー終了します。
    # AivisSpeech Engine では、CPU 推論時に ONNX Runtime が 1 つの演算に使うスレッド数として利用する
    parser.add_argument(
        "--cpu_num_threads",
        type=int,
        default=envs.cpu_num_threads or None,
        help=(
            "音声合成を行うスレッド数です。指定しない場合、代わりに環境変数 VV_CPU_NUM_THREADS の値が使われます。"
            "VV_CPU_NUM_THREADS が空文字列でなく数値でもない場合はエラー終了します。"
        ),
    )

    parser.add_argument(
        "--output_log_utf8",
        action="store_true",
        help=(
            "ログ出力を UTF-8 で行います。指定しない場合、代わりに環境変数 VV_OUTPUT_LOG_UTF8 の値が使われます。"
            "VV_OUTPUT_LOG_UTF8 の値が 1 の場合は UTF-8 で、0 または空文字、値がない場合は環境によって自動的に決定されます。"
        ),
    )

    parser.add_argument(
        "--cors_policy_mode",
        type=CorsPolicyMode,
        choices=[i.value for i in CorsPolicyMode],
        default=None,
        help=(
            "CORS の許可モード。all または localapps が指定できます。all はすべてを許可します。"
            "localapps はオリジン間リソース共有ポリシーを、app://. と localhost 関連、ブラウザ拡張 URI に限定します。"
            "その他のオリジンは allow_origin オプションで追加できます。デフォルトは localapps です。"
            "このオプションは --setting_file で指定される設定ファイルよりも優先されます。"
        ),
    )

    parser.add_argument(
        "--allow_origin",
        nargs="*",
        help=(
            "許可するオリジンを指定します。スペースで区切ることで複数指定できます。"
            "このオプションは --setting_file で指定される設定ファイルよりも優先されます。"
        ),
    )

    parser.add_argument(
        "--setting_file",
        type=Path,
        default=USER_SETTING_PATH,
        help="設定ファイルを指定できます。",
    )

    parser.add_argument(
        "--preset_file",
        type=Path,
        default=None,
        help=(
            "プリセットファイルを指定できます。"
            "指定がない場合、環境変数 VV_PRESET_FILE 、ユーザーディレクトリの presets.yaml を順に探します。"
        ),
    )

    parser.add_argument(
        "--disable_mutable_api",
        action="store_true",
        help=(
            "辞書登録や設定変更など、音声合成エンジンの静的なデータを変更する API を無効化します。"
            "指定しない場合、代わりに環境変数 VV_DISABLE_MUTABLE_API の値が使われます。"
            "VV_DISABLE_MUTABLE_API の値が 1 の場合は無効化で、0 または空文字、値がない場合は無視されます。"
        ),
    )

    parser.add_argument(
        "--disable_sentry",
        action="store_true",
        help="Sentry によるエラーログ収集を無効化します。",
    )

    args_dict = vars(parser.parse_args())

    # NOTE: 複数個の同名引数に基づいてリスト化されるため `CLIArgs` で複数形にリネームされている
    # args_dict["voicelib_dirs"] = args_dict.pop("voicelib_dir")
    # args_dict["runtime_dirs"] = args_dict.pop("runtime_dir")
    args_dict["allow_origins"] = args_dict.pop("allow_origin")

    # --host に 127.0.0.1 が指定されたとき、Windows 上で localhost でアクセスした際に
    # IPv6 でバインドされないことによる接続遅延を防ぐために、代わりに localhost を指定し IPv4 と IPv6 の両方でバインドする
    # ref: https://github.com/VOICEVOX/voicevox_engine/issues/1480
    if args_dict["host"] == "127.0.0.1":
        args_dict["host"] = "localhost"

    args = _cli_args_adapter.validate_python(args_dict)

    return args


def main() -> None:
    """AivisSpeech Engine を実行する"""

    # Windows でも multiprocessing を利用するために必要
    multiprocessing.freeze_support()

    # ユーザーの環境変数で hf_transfer が有効化されている場合に備え、事前に無効化しておく
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

    # 解析できないプロキシの環境変数があると、AivisHub API や Hugging Face Hub への通信のたびに例外が発生して起動できなくなるため、
    # 起動時に検証して利用できない値を取り除く
    remove_invalid_proxy_environment_variables()

    envs = read_environment_variables()
    if envs.output_log_utf8:
        set_output_log_utf8()

    args = read_cli_arguments(envs)
    if args.output_log_utf8:
        set_output_log_utf8()

    use_gpu = select_first_not_none([args.use_gpu, envs.use_gpu])

    # この PC の動作環境情報を取得
    # 起動時の可能な限り早い段階で実行結果をキャッシュしておくのが重要
    runtime_environment = collect_runtime_environment(
        inference_type="GPU" if use_gpu is True else "CPU"
    )

    # AivisHub API クライアントとイベントセッションを初期化
    ## except ブロックからも参照されるため、try の外で生成する
    aivishub_client = AivisHubClient()
    event_session = AivisSpeechEventSession(
        aivishub_client=aivishub_client,
        runtime_environment=runtime_environment,
    )

    try:
        # Sentry によるエラートラッキングを開始 (production 環境のみ有効)
        # ref: https://docs.sentry.io/platforms/python/integrations/fastapi/
        if not args.disable_sentry and __version__ != "latest":
            sentry_sdk.init(
                dsn="https://943843f6560b3d03b1b86dbb7ec8d363@o4508551725383680.ingest.us.sentry.io/4508555159470080",
                release=f"AivisSpeech-Engine@{__version__}",
                environment="production",
                # ユーザー環境だけで発生する既知エラーは送信前に破棄する
                ## Sentry 側で受信後に除外してもクォータは消費されるため、SDK 側で止める
                before_send=filter_sentry_event,
                # ローカルアプリではエラー以外の利用状況まで収集しない
                ## トレースとプロファイルは別クォータだが、費用対効果が低いため明示的に無効化する
                traces_sample_rate=0.0,
            )

        logger.info(f"AivisSpeech Engine version {__version__}")
        if args.disable_sentry:
            logger.info("Sentry error tracking is disabled.")
        logger.info(f"Engine root directory: {engine_root()}")
        logger.info(f"User data directory: {get_save_dir()}")

        # AivmManager を初期化
        aivm_manager = AivmManager(
            get_save_dir() / "Models",
            aivishub_client=aivishub_client,
        )

        # ごく稀に style_bert_vits2_tts_engine.py (が依存する onnxruntime) のインポート自体に失敗し
        # 例外が発生する環境があるようなので、例外をキャッチしてエラーログに出力できるよう、敢えてルーター初期化時にインポートする
        from voicevox_engine.tts_pipeline.style_bert_vits2_tts_engine import (
            StyleBertVITS2TTSEngine,
        )

        # AivisSpeech Engine 独自の StyleBertVITS2TTSEngine を通常の TTSEngine の代わりに利用
        tts_engines = TTSEngineManager()
        style_bert_vits2_tts_engine = StyleBertVITS2TTSEngine(
            aivm_manager,
            use_gpu=use_gpu,
            cpu_num_threads=args.cpu_num_threads,
            load_all_models=args.load_all_models,
        )
        tts_engines.register_engine(
            style_bert_vits2_tts_engine,
            MOCK_CORE_VERSION,
        )

        # AivisSpeech Engine の音声合成は VOICEVOX CORE を使わないため、CPU affinity を変更する configure_cpu_execution() は呼ばない
        ## プロセス全体の CPU affinity が変わると、実際の音声合成を担う ONNX Runtime の推論性能にも影響してしまう
        # cpu_num_threads = configure_cpu_execution(args.cpu_num_threads)
        cpu_num_threads = (
            args.cpu_num_threads if args.cpu_num_threads is not None else 0
        )
        core_manager = initialize_cores(
            use_gpu=use_gpu,
            cpu_num_threads=cpu_num_threads,
            voicelib_dirs=args.voicelib_dirs,
            voicevox_dir=args.voicevox_dir,
            runtime_dirs=args.runtime_dirs,
            enable_mock=args.enable_mock,
            load_all_models=args.load_all_models,
        )
        # tts_engines = make_tts_engines_from_cores(core_manager)
        song_engines = make_song_engines_from_cores(core_manager)
        # assert len(tts_engines.versions()) != 0, (
        #     "テキスト音声合成エンジンがありません。コアが見つからなかった可能性があります。"
        # )
        assert len(song_engines.versions()) != 0, (
            "歌声音声合成エンジンがありません。コアが見つからなかった可能性があります。"
        )

        cancellable_engine: CancellableEngine | None = None
        if args.enable_cancellable_synthesis:
            cancellable_engine = CancellableEngine(
                init_processes=args.init_processes,
                use_gpu=use_gpu,
                voicelib_dirs=args.voicelib_dirs,
                voicevox_dir=args.voicevox_dir,
                cpu_num_threads=cpu_num_threads,
                runtime_dirs=args.runtime_dirs,
                enable_mock=args.enable_mock,
            )

        setting_loader = SettingHandler(args.setting_file)
        settings = setting_loader.load()

        # 複数方式で指定可能な場合、優先度は上から「引数」「環境変数」「設定ファイル」「デフォルト値」

        host = select_first_not_none([args.host, envs.host, _DEFAULT_HOST])
        port = select_first_not_none([args.port, envs.port, _DEFAULT_PORT])

        cors_policy_mode = select_first_not_none(
            [args.cors_policy_mode, settings.cors_policy_mode]
        )

        setting_allow_origins = None
        if settings.allow_origin is not None:
            setting_allow_origins = settings.allow_origin.split(" ")
        allow_origin = select_first_not_none_or_none(
            [args.allow_origins, setting_allow_origins]
        )

        if envs.env_preset_path is not None and len(envs.env_preset_path) != 0:
            env_preset_path = Path(envs.env_preset_path)
        else:
            env_preset_path = None
        default_preset_path = get_save_dir() / "presets.yaml"
        preset_path = select_first_not_none(
            [args.preset_file, env_preset_path, default_preset_path]
        )
        preset_manager = PresetManager(preset_path)

        user_dict = UserDictionary()

        engine_manifest = load_manifest(engine_manifest_path())

        library_manager = LibraryManager(
            # get_save_dir() / "installed_libraries",
            # AivisSpeech では利用しない LibraryManager によるディレクトリ作成を防ぐため、get_save_dir() 直下を指定
            get_save_dir(),
            engine_manifest.supported_vvlib_manifest_version,
            engine_manifest.brand_name,
            engine_manifest.name,
            engine_manifest.uuid,
        )

        root_dir = select_first_not_none([args.voicevox_dir, engine_root()])
        character_info_dir = root_dir / "resources" / "character_info"
        # NOTE: ENGINE v0.19 以前向けに後方互換性を確保する
        if not character_info_dir.exists():
            character_info_dir = root_dir / "speaker_info"

        disable_mutable_api = args.disable_mutable_api or envs.disable_mutable_api

        # ASGI に準拠した AivisSpeech Engine アプリケーションを生成する
        app = generate_app(
            tts_engines,
            song_engines,
            aivm_manager,
            core_manager,
            setting_loader,
            preset_manager,
            user_dict,
            engine_manifest,
            library_manager,
            cancellable_engine,
            character_info_dir,
            cors_policy_mode,
            allow_origin,
            disable_mutable_api=disable_mutable_api,
            on_shutdown=lambda: event_session.send_shutdown(
                style_bert_vits2_tts_engine.get_synthesis_count
            ),
        )

        # 起動処理にのみに要したメモリを明示的に解放
        gc.collect()

        class _CustomUvicornServer(uvicorn.Server):
            """ソケット待ち受け開始を確認した直後に on_started に指定されたコールバックを呼ぶ Uvicorn サーバー。"""

            def __init__(
                self,
                config: uvicorn.Config,
                on_started: Callable[[], None],
            ) -> None:
                super().__init__(config)
                self._on_started = on_started

            async def startup(self, sockets: list[socket.socket] | None = None) -> None:
                await super().startup(sockets=sockets)
                if self.started:
                    self._on_started()

        def _on_server_started() -> None:
            """ソケット待ち受け開始直後にバックグラウンドで Startup 送信と Heartbeat を開始する。"""
            # イベントループを同期 HTTP 通信で停止させないよう、別スレッドで Startup に続けて Heartbeat を送信する
            # イベント送信時にいかなるエラーが発生してもメソッド内で吸収されるため、起動処理はそのまま継続する
            event_session.start_in_background(
                style_bert_vits2_tts_engine.get_synthesis_count
            )

        # AivisSpeech Engine サーバーを起動
        # NOTE: デフォルトは ASGI に準拠した HTTP/1.1 サーバー
        try:
            config = uvicorn.Config(
                app, host=host, port=port, log_config=LOGGING_CONFIG
            )
            server = _CustomUvicornServer(config, on_started=_on_server_started)
            try:
                server.run()
            except KeyboardInterrupt:
                pass
            if not server.started:
                # uvicorn.main.STARTUP_FAILURE と同じ終了コードで終了
                UVICORN_STARTUP_FAILURE = 3
                sys.exit(UVICORN_STARTUP_FAILURE)
        finally:
            event_session.stop_heartbeat()

    except SystemExit as ex:
        # ポート競合などで Uvicorn が待ち受け開始前に non-zero code で終了した場合、StartupFailed を送信して終了コードをそのまま返す
        event_session.stop_heartbeat()
        if ex.code not in (None, 0) and not event_session.has_started:
            event_session.send_startup_failed(traceback.format_exc())
        raise

    except Exception as ex:
        # 起動時にエラーが発生した場合、スタックトレースを取得した上で起動失敗イベントを AivisHub へ通知する
        event_session.stop_heartbeat()
        if not event_session.has_started:
            event_session.send_startup_failed(traceback.format_exc())
        logger.error("Unexpected error occurred during engine startup:", exc_info=ex)
        raise


if __name__ == "__main__":
    main()
