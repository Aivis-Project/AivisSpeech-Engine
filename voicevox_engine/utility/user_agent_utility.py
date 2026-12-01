"""ユーザーエージェント文字列を生成する utility"""

import json
import logging
import os
import platform
import plistlib
import re
import struct
from pathlib import Path
from typing import Annotated, Final, Literal, cast
from urllib.parse import quote

import GPUtil
import psutil
from cpuinfo import get_cpu_info
from pydantic import BaseModel, Field

from voicevox_engine import __version__
from voicevox_engine.logging import logger
from voicevox_engine.utility.path_utility import engine_root

# CI 環境の判定に利用する代表的な環境変数名
_CI_ENVIRONMENT_VARIABLES: tuple[str, ...] = (
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "CIRCLECI",
    "JENKINS_URL",
    "BUILDKITE",
    "TF_BUILD",
    "TRAVIS",
    "BITBUCKET_BUILD_NUMBER",
    "CODEBUILD_BUILD_ID",
)
# ASAR ヘッダー・package.json 読み取り時の上限バイト数
_MAX_ASAR_HEADER_BYTES = 16 * 1024 * 1024
_MAX_PACKAGE_JSON_BYTES = 1 * 1024 * 1024
# バージョン文字列の最大長 (AivisHub 側のカラム上限に合わせる)
_MAX_VERSION_LENGTH = 255

# RFC 9110 の tchar (製品トークンに許可される文字) のみを許可する正規表現
_VALID_VERSION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9!#$%&'*+\-.^_`|~]+$"
)


class AivisSpeechRuntimeEnvironment(BaseModel):
    """
    AivisSpeech Engine の実行環境情報。
    """

    engine_version: Annotated[
        str,
        Field(description="AivisSpeech Engine のバージョン"),
    ] = __version__
    editor_version: Annotated[
        str | None,
        Field(
            description="起動元の AivisSpeech エディタのバージョン (エンジン単体で起動した場合は null)"
        ),
    ] = None
    is_ci: Annotated[
        bool,
        Field(description="CI 環境で実行されているかどうか"),
    ] = False
    os_name: Annotated[str, Field(description="OS 名")]
    os_version: Annotated[str, Field(description="OS バージョン")]
    distribution: Annotated[
        str | None,
        Field(description="Linux ディストリビューション名 (存在しない場合は null)"),
    ]
    kernel_version: Annotated[
        str | None,
        Field(description="Linux カーネルバージョン (存在しない場合は null)"),
    ]
    is_docker: Annotated[bool, Field(description="Docker コンテナ環境かどうか")]
    architecture: Annotated[str, Field(description="アーキテクチャ名")]
    cpu_name: Annotated[str, Field(description="CPU 名")]
    gpu_names: Annotated[
        list[str],
        Field(description="検出された GPU 名の一覧 (GPU が存在しない場合は空リスト)"),
    ]
    total_memory_gb: Annotated[
        float,
        Field(description="物理メモリ総量 (GB)"),
    ]
    available_memory_gb: Annotated[
        float,
        Field(description="使用可能な物理メモリ量 (GB)"),
    ]
    inference_type: Annotated[
        Literal["CPU", "GPU"],
        Field(description="音声合成に利用する推論方式"),
    ]


# RuntimeEnvironment は inference_type ごとに計測され、プロセス終了までキャッシュされる
__runtime_environment_cache: dict[str, AivisSpeechRuntimeEnvironment] = {}


def detect_editor_version(engine_root_dir: Path | None = None) -> str | None:
    """
    起動元の AivisSpeech エディタのバージョンを取得する。
    AivisSpeech エディタ内の app.asar から package.json のバージョンを直接読み取るほか、フォールバックとして
    macOS では Info.plist を参照し、また開発環境などのエディタ同梱の AivisSpeech Engine ではない環境では
    環境変数 `AIVISSPEECH_EDITOR_VERSION` を参照する。

    Args:
        engine_root_dir (Path | None): エンジンのルートディレクトリ (未指定時は engine_root() を使用)

    Returns
    -------
        str | None: 検出された AivisSpeech エディタのバージョン (エンジン単体で起動した場合は None)
    """

    def sanitize_version_string(raw_version: object) -> str | None:
        """
        取得したバージョン文字列を正規化し、空でなく形式が有効な文字列のみを返す。

        Args:
            raw_version (object): 検証対象のバージョン値

        Returns
        -------
            str | None: 正規化済みのバージョン文字列 (無効な場合は None)
        """

        if not isinstance(raw_version, str):
            return None
        normalized = raw_version.strip()
        if (
            normalized == ""
            or len(normalized) > _MAX_VERSION_LENGTH
            or _VALID_VERSION_PATTERN.match(normalized) is None
        ):
            return None
        return normalized

    def read_editor_version_from_asar(asar_path: Path) -> str | None:
        """
        Electron の app.asar アーカイブから AivisSpeech の package.json バージョンを読み取る。

        Args:
            asar_path (Path): app.asar ファイルのパス

        Returns
        -------
            str | None: 読み取った AivisSpeech エディタのバージョン (取得失敗時は None)
        """

        try:
            if not asar_path.is_file():
                return None
            with asar_path.open("rb") as file:
                prefix = file.read(16)
                if len(prefix) < 16:
                    return None
                # ASAR 先頭 16 バイトの構成: 外側 Pickle のサイズ (4 バイト、固定値 4) / ヘッダー全体のサイズ (4 バイト) / 内側 Pickle のサイズ (4 バイト) / ヘッダー JSON のバイト長 (4 バイト)
                outer_pickle_size, header_size, inner_pickle_size, json_size = (
                    struct.unpack("<IIII", prefix)
                )
                if (
                    outer_pickle_size != 4
                    or header_size < 8
                    or inner_pickle_size != header_size - 4
                    or json_size == 0
                    or json_size > _MAX_ASAR_HEADER_BYTES
                    or json_size > inner_pickle_size - 4
                ):
                    return None
                header_raw = file.read(json_size)
                if len(header_raw) < json_size:
                    return None
                header = json.loads(header_raw.decode("utf-8"))
                files = header.get("files") if isinstance(header, dict) else None
                pkg_entry = (
                    files.get("package.json") if isinstance(files, dict) else None
                )
                if not isinstance(pkg_entry, dict):
                    return None
                offset_raw = pkg_entry.get("offset")
                size_raw = pkg_entry.get("size")
                if offset_raw is None or size_raw is None:
                    return None
                offset = int(offset_raw)
                size = int(size_raw)
                if offset < 0 or size <= 0 or size > _MAX_PACKAGE_JSON_BYTES:
                    return None
                file.seek(8 + header_size + offset)
                pkg_raw = file.read(size)
                if len(pkg_raw) < size:
                    return None
                pkg_json = json.loads(pkg_raw.decode("utf-8"))
                if not isinstance(pkg_json, dict):
                    return None
                pkg_name = pkg_json.get("name")
                if not isinstance(pkg_name, str) or pkg_name.lower() != "aivisspeech":
                    return None
                return sanitize_version_string(pkg_json.get("version"))
        except Exception as ex:
            logger.debug(
                f"Failed to read editor version from ASAR ({asar_path}):", exc_info=ex
            )
            return None

    def read_editor_version_from_info_plist(plist_path: Path) -> str | None:
        """
        macOS アプリバンドルの Info.plist から CFBundleShortVersionString を読み取る。

        Args:
            plist_path (Path): Info.plist ファイルのパス

        Returns
        -------
            str | None: 読み取った AivisSpeech エディタのバージョン (取得失敗時は None)
        """

        try:
            if not plist_path.is_file():
                return None
            with plist_path.open("rb") as file:
                plist_data = plistlib.load(file)
            if not isinstance(plist_data, dict):
                return None
            bundle_name = plist_data.get("CFBundleName")
            bundle_id = plist_data.get("CFBundleIdentifier")
            is_aivisspeech_bundle = (
                isinstance(bundle_name, str) and bundle_name.lower() == "aivisspeech"
            ) or (
                isinstance(bundle_id, str)
                and bundle_id.lower() == "com.aivis-project.aivisspeech"
            )
            if not is_aivisspeech_bundle:
                return None
            return sanitize_version_string(plist_data.get("CFBundleShortVersionString"))
        except Exception as ex:
            logger.debug(
                f"Failed to read editor version from Info.plist ({plist_path}):",
                exc_info=ex,
            )
            return None

    try:
        root_dir = engine_root_dir if engine_root_dir is not None else engine_root()

        # Windows / Linux 向け: <AppDir>/AivisSpeech(.exe) + <AppDir>/AivisSpeech-Engine/run(.exe)
        parent_dir = root_dir.parent
        if (parent_dir / "AivisSpeech.exe").is_file() or (
            parent_dir / "AivisSpeech"
        ).is_file():
            asar_version = read_editor_version_from_asar(
                parent_dir / "resources" / "app.asar"
            )
            if asar_version is not None:
                return asar_version

        # macOS 向け: AivisSpeech.app/Contents/Resources/AivisSpeech-Engine/run
        contents_dir = root_dir.parent.parent
        if (contents_dir / "MacOS" / "AivisSpeech").is_file():
            asar_version = read_editor_version_from_asar(
                contents_dir / "Resources" / "app.asar"
            )
            if asar_version is not None:
                return asar_version
            plist_version = read_editor_version_from_info_plist(
                contents_dir / "Info.plist"
            )
            if plist_version is not None:
                return plist_version

        # 開発環境など、エディタ同梱の AivisSpeech Engine ではない環境向けのフォールバック
        return sanitize_version_string(os.environ.get("AIVISSPEECH_EDITOR_VERSION"))
    except Exception as ex:
        logger.warning("Failed to detect bundled editor version:", exc_info=ex)
        return None


def is_ci_environment() -> bool:
    """
    代表的な CI 環境変数の有無から、CI 環境で実行されているかを判定する。

    Returns
    -------
        bool: CI 環境であれば True、通常環境であれば False
    """

    for env_name in _CI_ENVIRONMENT_VARIABLES:
        value = os.environ.get(env_name)
        if value is None:
            continue
        normalized = value.strip().lower()
        if normalized != "" and normalized not in ("0", "false"):
            return True
    return False


def collect_runtime_environment(
    inference_type: Literal["CPU", "GPU"],
) -> AivisSpeechRuntimeEnvironment:
    """
    ユーザーエージェント生成に必要な動作環境情報を構造化して取得する。

    一度収集した結果はキャッシュに格納され、プロセスが終了するまで再利用される。

    Parameters
    ----------
    inference_type : Literal["CPU", "GPU"]
        音声合成に利用する推論方式

    Returns
    -------
    runtime_environment : RuntimeEnvironment
        動作環境情報
    """

    cached_environment = __runtime_environment_cache.get(inference_type)
    if cached_environment is not None:
        return cached_environment

    def get_os_details() -> tuple[str, str, str | None, str | None]:
        """OS 名・バージョン・ディストリビューション・カーネルを取得する。"""
        try:
            raw_os_name = platform.system()
        except Exception as ex:
            logger.error("Failed to get OS name:", exc_info=ex)
            return "Unknown", "Unknown", None, None

        if raw_os_name == "Windows":
            try:
                wv = platform.win32_ver()
                os_version = wv[1] if wv[1] else "Unknown"
                return "Windows", os_version, None, None
            except Exception as ex:
                logger.warning("Failed to get Windows version:", exc_info=ex)
                return "Windows", "Unknown", None, None
        if raw_os_name == "Darwin":
            try:
                ver = platform.mac_ver()[0]
                os_version = ver if ver else "Unknown"
                return "macOS", os_version, None, None
            except Exception as ex:
                logger.warning("Failed to get macOS version:", exc_info=ex)
                return "macOS", "Unknown", None, None
        if raw_os_name == "Linux":
            kernel_version = "Unknown"
            try:
                kernel_version = platform.release()
            except Exception as ex:
                logger.warning("Failed to get Linux kernel version:", exc_info=ex)
            distribution = None
            try:
                with open("/etc/os-release", encoding="utf-8") as file:
                    for line in file:
                        if line.startswith("PRETTY_NAME="):
                            distribution = line.split("=")[1].strip().strip('"')
                            break
            except Exception as ex:
                logger.warning("Failed to read /etc/os-release:", exc_info=ex)
            os_version = distribution if distribution is not None else "Unknown"
            return "Linux", os_version, distribution, kernel_version
        return raw_os_name, "Unknown", None, None

    def get_architecture() -> str:
        """アーキテクチャ情報を取得する。エラー時は 'Unknown' を返す。"""
        try:
            return platform.machine()
        except Exception as ex:
            logger.error("Failed to get architecture information:", exc_info=ex)
            return "Unknown"

    def get_cpu_name() -> str:
        """CPU 名を取得する。エラー時は 'Unknown' を返す。"""
        try:
            cpu_info = get_cpu_info()
            return cast(str, cpu_info.get("brand_raw", "Unknown"))
        except Exception as ex:
            logger.error("Failed to get CPU information:", exc_info=ex)
            return "Unknown"

    def get_gpu_names() -> list[str]:
        """GPU 名一覧を取得する。エラー時は ['Unknown'] を返す。"""
        try:
            os_name = platform.system()
            if os_name == "Windows":
                try:
                    import wmi  # type: ignore

                    w = wmi.WMI()
                    gpus = w.Win32_VideoController()
                    names = [gpu.Name for gpu in gpus if hasattr(gpu, "Name")]
                    return names if names else ["Unknown"]
                except Exception as ex:
                    logger.warning(
                        "Failed to get Windows GPU information:", exc_info=ex
                    )
                    return ["Unknown"]
            if os_name == "Linux":
                try:
                    gpus = GPUtil.getGPUs()
                    names = [gpu.name for gpu in gpus if hasattr(gpu, "name")]
                    return names if names else ["NoGPU"]
                except Exception as ex:
                    logger.warning("Failed to get Linux GPU information:", exc_info=ex)
                    return ["Unknown"]
            return ["Unknown"]
        except Exception as ex:
            logger.error("Failed to get GPU information:", exc_info=ex)
            return ["Unknown"]

    def get_memory_info() -> tuple[float, float]:
        """メモリ情報 (総量・使用可能量) を取得する。"""
        vm = psutil.virtual_memory()
        total_gb = round(vm.total / (1024**3), 1)
        available_gb = round(vm.available / (1024**3), 1)
        return total_gb, available_gb

    def is_docker() -> bool:
        """Docker コンテナ内で実行されているかを判定する。"""
        try:
            if os.path.exists("/.dockerenv"):
                return True
            try:
                with open("/proc/1/cgroup", encoding="utf-8") as file:
                    for line in file:
                        if "docker" in line or "kubepods" in line:
                            return True
            except (FileNotFoundError, PermissionError) as ex:
                logger.debug("Docker check - could not read cgroup file:", exc_info=ex)
            return False
        except Exception as ex:
            logger.error("Failed to check Docker environment:", exc_info=ex)
            return False

    try:
        os_name, os_version, distribution, kernel_version = get_os_details()
        architecture = get_architecture()
        cpu_name = get_cpu_name()
        gpu_names = get_gpu_names()
        total_gb, available_gb = get_memory_info()
        is_docker_env = is_docker()
        editor_version = detect_editor_version()
        is_ci_env = is_ci_environment()

        # Mac では GPU 情報が取得できないため CPU 名を代替として設定する
        if platform.system() == "Darwin" and (
            len(gpu_names) == 0 or all(name == "Unknown" for name in gpu_names)
        ):
            gpu_names = [cpu_name]

        runtime_environment = AivisSpeechRuntimeEnvironment(
            engine_version=__version__,
            editor_version=editor_version,
            is_ci=is_ci_env,
            os_name=os_name,
            os_version=os_version,
            distribution=distribution,
            kernel_version=kernel_version,
            is_docker=is_docker_env,
            architecture=architecture,
            cpu_name=cpu_name,
            gpu_names=gpu_names,
            total_memory_gb=total_gb,
            available_memory_gb=available_gb,
            inference_type=inference_type,
        )
        __runtime_environment_cache[inference_type] = runtime_environment
        return runtime_environment
    except Exception as ex:
        logger.error("Failed to collect runtime environment information:", exc_info=ex)
        total_gb, available_gb = get_memory_info()
        fallback_environment = AivisSpeechRuntimeEnvironment(
            engine_version=__version__,
            editor_version=detect_editor_version(),
            is_ci=is_ci_environment(),
            os_name="Unknown",
            os_version="Unknown",
            distribution=None,
            kernel_version=None,
            is_docker=False,
            architecture="Unknown",
            cpu_name="Unknown",
            gpu_names=["Unknown"],
            total_memory_gb=total_gb,
            available_memory_gb=available_gb,
            inference_type=inference_type,
        )
        __runtime_environment_cache[inference_type] = fallback_environment
        return fallback_environment


def generate_user_agent(inference_type: Literal["CPU", "GPU"] = "CPU") -> str:
    """
    ユーザーエージェント文字列を生成する。

    エラーが発生した場合でも、最低限の情報を含むユーザーエージェント文字列を返す。

    Parameters
    ----------
    inference_type : Literal["CPU", "GPU"]
        音声合成に利用する推論方式

    Returns
    -------
    user_agent : str
        ユーザーエージェント文字列
    """

    try:
        runtime_environment = collect_runtime_environment(inference_type)

        os_info = runtime_environment.os_name
        if runtime_environment.os_version != "Unknown":
            os_info = f"{os_info}/{runtime_environment.os_version}"
        else:
            os_info = f"{os_info}/Unknown"
        if (
            runtime_environment.os_name == "Linux"
            and runtime_environment.kernel_version is not None
            and runtime_environment.kernel_version != "Unknown"
        ):
            os_info = f"{os_info} (Kernel: {runtime_environment.kernel_version})"

        gpu_info = ", ".join(runtime_environment.gpu_names)
        if not gpu_info:
            gpu_info = "Unknown"

        if (
            runtime_environment.available_memory_gb is not None
            and runtime_environment.total_memory_gb is not None
        ):
            mem_info = (
                f"{runtime_environment.available_memory_gb}GB:"
                f"{runtime_environment.total_memory_gb}GB"
            )
        else:
            mem_info = "Unknown"

        docker_flag = " Docker;" if runtime_environment.is_docker is True else ""
        editor_suffix = (
            f" AivisSpeech/{runtime_environment.editor_version}"
            if runtime_environment.editor_version
            else ""
        )

        user_agent = (
            f"AivisSpeech-Engine/{__version__} "
            f"({os_info}; {runtime_environment.architecture};"
            f"{docker_flag} "
            f"CPU/{runtime_environment.cpu_name}; "
            f"GPU/{gpu_info}; "
            f"Memory/{mem_info}; "
            f"Inference/{runtime_environment.inference_type})"
            f"{editor_suffix}"
        )

        # RFC 7231 に準拠した User-Agent 文字列にするため、問題のある文字のみを URL エンコードする
        # safe パラメータで指定した文字（括弧、スラッシュ、セミコロン、等号、コロン、スペース、ハイフン、ピリオド）はそのまま残す
        encoded_user_agent = quote(user_agent, safe="()/;=: -.")
        return encoded_user_agent

    except Exception as ex:
        # 最悪の場合のフォールバック
        logger.error("Failed to generate user agent string:", exc_info=ex)
        return f"AivisSpeech-Engine/{__version__}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    print(generate_user_agent("CPU"))
