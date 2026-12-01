"""user_agent_utility.py のユニットテスト"""

import json
import plistlib
import struct
from pathlib import Path

import pytest

from voicevox_engine import __version__
from voicevox_engine.utility import user_agent_utility
from voicevox_engine.utility.user_agent_utility import (
    collect_runtime_environment,
    detect_editor_version,
    generate_user_agent,
    is_ci_environment,
)


def _write_minimal_asar(asar_path: Path, package_json: dict[str, object]) -> None:
    """
    テスト用の最小 Electron app.asar ファイルを生成する。

    Args:
        asar_path (Path): 出力先 app.asar パス
        package_json (dict[str, object]): 格納する package.json の内容
    """

    pkg_bytes = json.dumps(package_json).encode("utf-8")
    header_obj = {
        "files": {
            "package.json": {
                "size": len(pkg_bytes),
                "offset": "0",
            }
        }
    }
    header_json_bytes = json.dumps(header_obj).encode("utf-8")
    # Chromium Pickle は 4 バイト境界にパディングされる
    pad_len = (4 - (len(header_json_bytes) % 4)) % 4
    header_padded = header_json_bytes + (b"\x00" * pad_len)
    inner_pickle_size = 4 + len(header_padded)
    outer_header_size = 4 + inner_pickle_size

    asar_path.parent.mkdir(parents=True, exist_ok=True)
    with asar_path.open("wb") as file:
        file.write(
            struct.pack(
                "<IIII",
                4,
                outer_header_size,
                inner_pickle_size,
                len(header_json_bytes),
            )
        )
        file.write(header_padded)
        file.write(pkg_bytes)


def test_detect_editor_version_reads_windows_bundled_asar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows でエディタ内の app.asar からエディタバージョンを取得できることを確認する。"""

    monkeypatch.delenv("AIVISSPEECH_EDITOR_VERSION", raising=False)
    app_dir = tmp_path / "AivisSpeech"
    engine_dir = app_dir / "AivisSpeech-Engine"
    engine_dir.mkdir(parents=True)
    (app_dir / "AivisSpeech.exe").write_bytes(b"")
    _write_minimal_asar(
        app_dir / "resources" / "app.asar",
        {"name": "AivisSpeech", "version": "1.3.0"},
    )

    assert detect_editor_version(engine_dir) == "1.3.0"


def test_detect_editor_version_reads_macos_bundled_asar_and_info_plist_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """macOS でエディタ内の app.asar と、フォールバック先の Info.plist の両方からエディタバージョンを取得できることを確認する。"""

    monkeypatch.delenv("AIVISSPEECH_EDITOR_VERSION", raising=False)
    contents_dir = tmp_path / "AivisSpeech.app" / "Contents"
    engine_dir = contents_dir / "Resources" / "AivisSpeech-Engine"
    engine_dir.mkdir(parents=True)
    macos_bin = contents_dir / "MacOS" / "AivisSpeech"
    macos_bin.parent.mkdir(parents=True)
    macos_bin.write_bytes(b"")

    # Info.plist フォールバック
    with (contents_dir / "Info.plist").open("wb") as file:
        plistlib.dump(
            {
                "CFBundleName": "AivisSpeech",
                "CFBundleShortVersionString": "1.1.0-dev",
            },
            file,
        )
    assert detect_editor_version(engine_dir) == "1.1.0-dev"

    # app.asar が存在する場合は app.asar を優先する
    _write_minimal_asar(
        contents_dir / "Resources" / "app.asar",
        {"name": "AivisSpeech", "version": "1.3.0"},
    )
    assert detect_editor_version(engine_dir) == "1.3.0"


def test_detect_editor_version_returns_none_for_standalone_and_uses_env_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """エンジン単体で配置されている場合は None を返し、環境変数 AIVISSPEECH_EDITOR_VERSION が設定されている場合はその値をフォールバックとして返すことを確認する。"""

    engine_dir = tmp_path / "standalone-engine"
    engine_dir.mkdir(parents=True)

    monkeypatch.delenv("AIVISSPEECH_EDITOR_VERSION", raising=False)
    assert detect_editor_version(engine_dir) is None

    monkeypatch.setenv("AIVISSPEECH_EDITOR_VERSION", " 1.3.0-dev ")
    assert detect_editor_version(engine_dir) == "1.3.0-dev"

    # 空白や区切り記号を含む不正な環境変数は User-Agent 仕様違反を防ぐため無視する
    monkeypatch.setenv("AIVISSPEECH_EDITOR_VERSION", "1.3.1 preview/2")
    assert detect_editor_version(engine_dir) is None
    monkeypatch.setenv("AIVISSPEECH_EDITOR_VERSION", "1.3.1:preview=2")
    assert detect_editor_version(engine_dir) is None


def test_detect_editor_version_rejects_malformed_asar_header_and_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """不正な ASAR ヘッダーを拒否し、後続の Info.plist フォールバックへ進むことを確認する。"""

    monkeypatch.delenv("AIVISSPEECH_EDITOR_VERSION", raising=False)
    contents_dir = tmp_path / "AivisSpeech.app" / "Contents"
    engine_dir = contents_dir / "Resources" / "AivisSpeech-Engine"
    engine_dir.mkdir(parents=True)
    macos_bin = contents_dir / "MacOS" / "AivisSpeech"
    macos_bin.parent.mkdir(parents=True)
    macos_bin.write_bytes(b"")

    with (contents_dir / "Info.plist").open("wb") as file:
        plistlib.dump(
            {
                "CFBundleName": "AivisSpeech",
                "CFBundleShortVersionString": "1.2.3",
            },
            file,
        )

    # 外側や内側の Pickle サイズが 0 になっている不正な ASAR ファイルを配置する
    pkg_bytes = json.dumps({"name": "AivisSpeech", "version": "9.9.9"}).encode("utf-8")
    header_json = json.dumps(
        {"files": {"package.json": {"size": len(pkg_bytes), "offset": "0"}}}
    ).encode("utf-8")
    asar_path = contents_dir / "Resources" / "app.asar"
    asar_path.parent.mkdir(parents=True, exist_ok=True)
    with asar_path.open("wb") as file:
        file.write(struct.pack("<IIII", 0, 8 + len(header_json), 0, len(header_json)))
        file.write(header_json)
        file.write(pkg_bytes)

    assert detect_editor_version(engine_dir) == "1.2.3"


def test_is_ci_environment_detects_ci_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """代表的な CI 環境変数の値に応じて is_ci_environment() が正しく判定することを確認する。"""

    for env_name in user_agent_utility._CI_ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(env_name, raising=False)

    assert is_ci_environment() is False

    monkeypatch.setenv("CI", "false")
    assert is_ci_environment() is False

    monkeypatch.setenv("CI", "0")
    assert is_ci_environment() is False

    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert is_ci_environment() is True


def test_collect_runtime_environment_and_user_agent_include_editor_version_and_ci(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """収集した実行環境情報と User-Agent に、エンジンバージョン・エディタバージョン・CI 環境の判定結果が反映されることを確認する。"""

    user_agent_utility.__runtime_environment_cache.clear()
    monkeypatch.setattr(user_agent_utility, "detect_editor_version", lambda: "1.3.0")
    monkeypatch.setattr(user_agent_utility, "is_ci_environment", lambda: True)

    env = collect_runtime_environment("CPU")
    assert env.engine_version == __version__
    assert env.editor_version == "1.3.0"
    assert env.is_ci is True

    ua = generate_user_agent("CPU")
    assert ua.startswith(f"AivisSpeech-Engine/{__version__} (")
    assert ua.endswith(") AivisSpeech/1.3.0")

    # エンジン単体で起動した場合は AivisSpeech/<version> トークンを省略する
    user_agent_utility.__runtime_environment_cache.clear()
    monkeypatch.setattr(user_agent_utility, "detect_editor_version", lambda: None)
    monkeypatch.setattr(user_agent_utility, "is_ci_environment", lambda: False)

    standalone_env = collect_runtime_environment("CPU")
    assert standalone_env.editor_version is None
    assert standalone_env.is_ci is False
    standalone_ua = generate_user_agent("CPU")
    assert "AivisSpeech/" not in standalone_ua
