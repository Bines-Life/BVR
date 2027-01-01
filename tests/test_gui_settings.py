"""GUI 配置持久化、配置对话框与处理流程的回归测试喵。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from bvr.gui.session import load_session


def _input_session(root: Path):
    source = root / "input.wav"
    sf.write(source, np.zeros(1024), 16000)
    return load_session(source, 16000)


def _write_project(path: Path, kind: str = "speech") -> None:
    key = "speech.01" if kind == "speech" else "music.vocals"
    (path / "tracks").mkdir(parents=True)
    tracks = [
        {"kind": "master", "track_id": "master", "file": "master.wav"},
        {
            "kind": kind,
            "track_id": key,
            "file": f"tracks/{key}.wav",
            "display_name": key,
        },
    ]
    for track in tracks:
        sf.write(path / track["file"], np.zeros(1024), 16000)
    data = {
        "schema_version": "bvr.timeline.v1",
        "master_file": "master.wav",
        "tracks": tracks,
    }
    (path / "timeline.json").write_text(json.dumps(data), encoding="utf-8")


def test_gui_config_round_trip_and_invalid_fallback(tmp_path) -> None:
    """配置能原子保存、原样读回，损坏或非法字段逐项回退默认值喵。"""
    from bvr.gui.config import GuiConfig, config_path, load_config, save_config

    assert GuiConfig() == GuiConfig(use_itn=True, asr=True, single="all")
    with pytest.raises(ValueError, match="single"):
        GuiConfig(single="music")

    path = tmp_path / "nested" / "gui_config.json"
    config = GuiConfig(use_itn=False, asr=False, single="vocal")
    assert save_config(config, path) == path
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "use_itn": False,
        "asr": False,
        "single": "vocal",
    }
    assert load_config(path) == config
    assert load_config(tmp_path / "missing.json") == GuiConfig()

    path.write_text("{broken", encoding="utf-8")
    assert load_config(path) == GuiConfig()
    path.write_text(
        json.dumps({"use_itn": "yes", "asr": 1, "single": "music"}),
        encoding="utf-8",
    )
    assert load_config(path) == GuiConfig()
    path.write_text(json.dumps({"asr": False}), encoding="utf-8")
    assert load_config(path) == GuiConfig(asr=False)

    assert config_path().name == "gui_config.json"


def test_config_dialog_dependencies_and_explanations(qt_app) -> None:
    """vocal 模式禁用 ASR/ITN，关闭 ASR 时 ITN 置灰，说明文案齐全喵。"""
    from bvr.gui.settings import ConfigDialog, GuiConfig

    dialog = ConfigDialog(GuiConfig())
    assert dialog.asr_check.isChecked()
    assert dialog.itn_check.isChecked()
    assert dialog.single_value() == "all"
    assert dialog.itn_check.isEnabled()
    assert dialog.vocal_note.isHidden()
    assert "timeline.asr.json" in dialog.asr_hint.text()
    assert "标点" in dialog.itn_hint.text()

    dialog.asr_check.setChecked(False)
    assert not dialog.itn_check.isEnabled()
    assert dialog.result_config() == GuiConfig(asr=False)
    dialog.asr_check.setChecked(True)
    assert dialog.itn_check.isEnabled()

    dialog.single_buttons["vocal"].setChecked(True)
    assert not dialog.asr_check.isEnabled()
    assert not dialog.itn_check.isEnabled()
    assert not dialog.vocal_note.isHidden()
    assert dialog.result_config() == GuiConfig(single="vocal")

    dialog.single_buttons["speech"].setChecked(True)
    assert dialog.asr_check.isEnabled()
    assert dialog.itn_check.isEnabled()
    assert dialog.vocal_note.isHidden()
    assert dialog.result_config() == GuiConfig(single="speech")


def test_command_builders_and_project_speech_detection(tmp_path) -> None:
    """GUI 子进程参数包含 single/ITN 配置，且能识别工程里是否有 speech 轨喵。"""
    from bvr.gui.commands import (
        _project_has_speech,
        decompose_command,
        transcribe_command,
    )

    decompose = decompose_command(
        Path("input.wav"), Path("out"), "speech", models_dir="/models"
    )
    assert decompose[:4] == ["-m", "bvr", "decompose", "input.wav"]
    assert decompose[decompose.index("--single") + 1] == "speech"
    assert decompose[decompose.index("--models-dir") + 1] == "/models"

    transcribe = transcribe_command(Path("project"), use_itn=False)
    assert transcribe == [
        "-m",
        "bvr",
        "transcribe",
        "project",
        "--progress",
        "--no-itn",
    ]
    assert "--no-itn" not in transcribe_command(Path("project"), use_itn=True)
    assert "--progress" in transcribe_command(Path("project"), use_itn=True)
    assert "--progress" in decompose

    project = tmp_path / "project"
    project.mkdir()
    assert not _project_has_speech(project)
    (project / "timeline.json").write_text("{broken", encoding="utf-8")
    assert not _project_has_speech(project)
    (project / "timeline.json").write_text(
        json.dumps({"tracks": [{"kind": "master"}]}), encoding="utf-8"
    )
    assert not _project_has_speech(project)
    (project / "timeline.json").write_text(
        json.dumps({"tracks": [{"kind": "master"}, {"kind": "speech"}]}),
        encoding="utf-8",
    )
    assert _project_has_speech(project)


def test_window_pipeline_runs_asr_before_loading_project(
    qt_app, monkeypatch, tmp_path
) -> None:
    """分轨成功后按配置启动 ASR，完成后才把临时工程改名并重载喵。"""
    from PySide6.QtCore import QProcess

    from bvr.gui.settings import GuiConfig
    from bvr.gui.window import Window

    monkeypatch.setattr(
        "bvr.gui.window.load_config",
        lambda: GuiConfig(use_itn=False, asr=True, single="all"),
    )
    window = Window(models_dir="/models")
    fake = FakeProcess()
    window.process = fake
    window.session = _input_session(tmp_path)
    opened: list[tuple[Path, bool]] = []
    monkeypatch.setattr(
        window,
        "open_path",
        lambda path, keep_input=False: opened.append((path, keep_input)),
    )

    window.decompose(tmp_path)
    assert window._task == "decompose"
    assert "--single" in fake.calls[0][1]
    assert fake.calls[0][1][fake.calls[0][1].index("--single") + 1] == "all"
    staged = Path(window.stage.name) / "project"
    _write_project(staged)

    window._process_finished(0, QProcess.ExitStatus.NormalExit)
    assert window._task == "asr"
    assert len(fake.calls) == 2
    assert fake.calls[1][1][:4] == [
        "-m",
        "bvr",
        "transcribe",
        str(staged),
    ]
    assert "--no-itn" in fake.calls[1][1]
    assert "--models-dir" in fake.calls[1][1]

    (staged / "timeline.asr.json").write_text("{}", encoding="utf-8")
    window._process_finished(0, QProcess.ExitStatus.NormalExit)
    target = tmp_path / "input.bvr"
    assert target.is_dir()
    assert window.stage is None
    assert window._task is None
    assert opened == [(target, True)]


@pytest.mark.parametrize(
    ("config", "track_kind"),
    [
        ("asr-off", "speech"),
        ("vocal-only", "music_vocals"),
    ],
)
def test_window_skips_asr_when_disabled_or_no_speech(
    qt_app, monkeypatch, tmp_path, config, track_kind
) -> None:
    """关闭 ASR 或仅 vocal 模式不会启动转写子进程，分轨完成后直接打开工程喵。"""
    from PySide6.QtCore import QProcess

    from bvr.gui.settings import GuiConfig
    from bvr.gui.window import Window

    gui_config = (
        GuiConfig(asr=False, single="all")
        if config == "asr-off"
        else GuiConfig(asr=True, single="vocal")
    )
    monkeypatch.setattr("bvr.gui.window.load_config", lambda: gui_config)
    window = Window()
    fake = FakeProcess()
    window.process = fake
    window.session = _input_session(tmp_path)
    opened: list[tuple[Path, bool]] = []
    monkeypatch.setattr(
        window,
        "open_path",
        lambda path, keep_input=False: opened.append((path, keep_input)),
    )

    window.decompose(tmp_path)
    staged = Path(window.stage.name) / "project"
    _write_project(staged, track_kind)
    window._process_finished(0, QProcess.ExitStatus.NormalExit)
    assert len(fake.calls) == 1
    assert window._task is None and window.stage is None
    assert opened == [(tmp_path / "input.bvr", True)]


def test_window_rerun_asr_uses_current_itn_and_reloads(
    qt_app, monkeypatch, tmp_path
) -> None:
    """已有工程可按当前 ITN 配置重跑 ASR，并在成功后重新加载字幕喵。"""
    from PySide6.QtCore import QProcess

    from bvr.gui.settings import GuiConfig
    from bvr.gui.window import Window

    monkeypatch.setattr(
        "bvr.gui.window.load_config",
        lambda: GuiConfig(use_itn=True, asr=False, single="all"),
    )
    window = Window()
    fake = FakeProcess()
    window.process = fake
    project = tmp_path / "input.bvr"
    _write_project(project)
    window.session = load_session(project, 16000)
    window._controls()
    assert not window.asr_button.isHidden()
    assert window.asr_button.isEnabled()
    opened: list[tuple[Path, bool]] = []
    monkeypatch.setattr(
        window,
        "open_path",
        lambda path, keep_input=False: opened.append((path, keep_input)),
    )

    window.rerun_asr()
    assert window._task == "rerun"
    assert fake.calls[0][1][:4] == ["-m", "bvr", "transcribe", str(project)]
    assert "--no-itn" not in fake.calls[0][1]
    window._process_finished(0, QProcess.ExitStatus.NormalExit)
    assert window._task is None
    assert opened == [(project, True)]
    assert window._pending_load_status == ("字幕已更新", False)


def test_window_config_dialog_saves_and_applies_config(qt_app, monkeypatch) -> None:
    """确认配置对话框后保存到磁盘，并把新配置立即用于后续处理喵。"""
    from PySide6.QtWidgets import QDialog

    from bvr.gui.settings import GuiConfig
    from bvr.gui.window import Window

    monkeypatch.setattr("bvr.gui.window.load_config", lambda: GuiConfig())
    saved: list[GuiConfig] = []

    class FakeDialog:
        def __init__(self, config, parent):
            self.initial = config

        def setStyleSheet(self, style):
            self.style = style

        def exec(self):
            return QDialog.DialogCode.Accepted

        def result_config(self):
            return GuiConfig(use_itn=False, asr=True, single="speech")

    monkeypatch.setattr("bvr.gui.window.ConfigDialog", FakeDialog)
    monkeypatch.setattr("bvr.gui.window.save_config", saved.append)
    window = Window()
    window.open_config()
    expected = GuiConfig(use_itn=False, asr=True, single="speech")
    assert window.config == expected
    assert saved == [expected]


class FakeProcess:
    """记录子进程启动参数的替身，测试不需要真的拉起 CLI喵。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self.stderr = b""

    def start(self, program: str, args: list[str]) -> None:
        self.calls.append((program, list(args)))

    def readAllStandardError(self):
        value = self.stderr
        return SimpleNamespace(data=lambda: value)

    def errorString(self) -> str:
        return "cannot start"


@pytest.fixture
def prepared_window(qt_app, monkeypatch):
    from bvr.gui.settings import GuiConfig
    from bvr.gui.window import Window

    monkeypatch.setattr("bvr.gui.window.load_config", lambda: GuiConfig())
    window = Window()
    window.process = FakeProcess()
    monkeypatch.setattr(window, "open_path", Mock())
    return window


@pytest.mark.parametrize("name", ["other.json", "timeline.asr.json"])
def test_alternate_manifest_is_playback_only(prepared_window, tmp_path, name):
    window = prepared_window
    _write_project(tmp_path)
    manifest = tmp_path / "timeline.json"
    alternative = tmp_path / name
    alternative.write_bytes(manifest.read_bytes())
    window.session = load_session(alternative, 16000)
    window._controls()
    assert (
        len(window.session.lanes) == 2 and window.session.project == tmp_path.resolve()
    )
    assert not window.asr_button.isEnabled() and window.asr_button.isHidden()
    window.rerun_asr()
    assert not window.process.calls


@pytest.mark.parametrize("when", ["before", "running", "loading"])
@pytest.mark.parametrize(
    "part", ["project", "timeline.json", "master.wav", "tracks/speech.01.wav"]
)
def test_rerun_rejects_replaced_inputs(prepared_window, tmp_path, when, part):
    from PySide6.QtCore import QProcess

    window = prepared_window
    project = tmp_path / "input.bvr"
    _write_project(project)
    opened = load_session(project, 16000)
    window.session = opened
    if when != "before":
        window.rerun_asr()
    if when == "loading":
        window._process_finished(0, QProcess.ExitStatus.NormalExit)
        window.open_path.assert_called_once()
    if part == "project":
        project.rename(tmp_path / "old")
        _write_project(project)
    else:
        entry = project / part
        entry.rename(tmp_path / "old")
        entry.write_bytes((tmp_path / "old").read_bytes())
    if when == "before":
        window.rerun_asr()
        assert not window.process.calls
    elif when == "running":
        window._process_finished(0, QProcess.ExitStatus.NormalExit)
        window.open_path.assert_not_called()
    else:
        window.loader = SimpleNamespace(
            result=load_session(project, 16000), deleteLater=Mock()
        )
        window._loaded(True)
    assert window.session is opened
    assert window.message.objectName() == "error" and "已更改" in window.message.text()
    assert window._pending_load_status is None and not window.busy


@pytest.mark.parametrize("when", ["before", "running", "asr"])
def test_decompose_rejects_replaced_source(prepared_window, tmp_path, when):
    from PySide6.QtCore import QProcess

    window = prepared_window
    window.session = _input_session(tmp_path)
    if when != "before":
        window.decompose(tmp_path)
        _write_project(window.stage.project)
    if when == "asr":
        window._process_finished(0, QProcess.ExitStatus.NormalExit)
        (window.stage.project / "timeline.asr.json").write_text("{}")
    source = window.session.source
    source.rename(tmp_path / "original.wav")
    source.write_bytes((tmp_path / "original.wav").read_bytes())
    if when == "before":
        window.decompose(tmp_path)
    else:
        window._process_finished(0, QProcess.ExitStatus.NormalExit)
    assert len(window.process.calls) == {"before": 0, "running": 1, "asr": 2}[when]
    window.open_path.assert_not_called()
    assert not window.busy and window.message.objectName() == "error"
    assert not (tmp_path / "input.bvr").exists()
    assert not list(tmp_path.glob(".bvr-*"))


@pytest.mark.parametrize(
    "failure", ["decompose", "asr", "asr_start", "asr_after_write"]
)
def test_gui_failure_retains_only_a_completed_project(
    prepared_window, tmp_path, failure
):
    from PySide6.QtCore import QProcess

    window = prepared_window
    window.session = _input_session(tmp_path)
    window.decompose(tmp_path)
    if failure != "decompose":
        _write_project(window.stage.project)
        window._process_finished(0, QProcess.ExitStatus.NormalExit)
    if failure == "asr_after_write":
        from bvr.asr.project import write_project_transcript

        transcriber = SimpleNamespace(
            language="auto", use_itn=True, transcribe=lambda *a, **k: []
        )
        write_project_transcript(transcriber, window.stage.project)
    if failure == "asr_start":
        window._process_error(QProcess.ProcessError.FailedToStart)
    else:
        window._process_finished(1, QProcess.ExitStatus.NormalExit)
    assert not window.busy and not list(tmp_path.glob(".bvr-*"))
    target = tmp_path / "input.bvr"
    if failure == "decompose":
        window.open_path.assert_not_called()
        assert not target.exists()
    else:
        window.open_path.assert_called_once_with(target, keep_input=True)
        assert len(load_session(target, 16000).lanes) == 2
        assert window._pending_load_status[1]
        assert (target / "timeline.asr.json").exists() == (failure == "asr_after_write")


@pytest.mark.parametrize("rerun", [False, True])
def test_background_load_does_not_accept_a_temporarily_redirected_alias(
    prepared_window, tmp_path, rerun
):
    window = prepared_window
    a, b = tmp_path / "A", tmp_path / "B"
    _write_project(a)
    _write_project(b)
    alias = tmp_path / "playing"
    try:
        alias.symlink_to(a, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("需要符号链接")
    original = load_session(alias, 16000) if rerun else None
    window.session = original
    alias.unlink()
    alias.symlink_to(b, target_is_directory=True)
    result = load_session(alias, 16000)
    alias.unlink()
    alias.symlink_to(a, target_is_directory=True)
    if original is not None:
        original.check()
    window.loader = SimpleNamespace(result=result, deleteLater=Mock())
    window._loaded(rerun)
    assert window.session is original and window.message.objectName() == "error"


def test_decompose_binds_the_physical_input_but_names_the_project_after_the_alias(
    prepared_window, tmp_path
):
    from PySide6.QtCore import QProcess

    window = prepared_window
    a, b = tmp_path / "A.wav", tmp_path / "B.wav"
    sf.write(a, np.full(2048, 0.25), 16000)
    sf.write(b, np.full(2048, -0.25), 16000)
    source = tmp_path / "试听.wav"
    try:
        source.symlink_to(a)
    except (OSError, NotImplementedError):
        pytest.skip("需要符号链接")
    window.session = load_session(source, 16000)
    window.decompose(tmp_path)
    source.unlink()
    source.symlink_to(b)
    received = load_session(window.process.calls[0][1][3], 16000)
    assert received.lanes[0].samples[0, 0] == 0.25
    source.unlink()
    source.symlink_to(a)
    _write_project(window.stage.project, "music_vocals")
    window._process_finished(0, QProcess.ExitStatus.NormalExit)
    window.open_path.assert_called_once_with(tmp_path / "试听.bvr", keep_input=True)


def test_window_parses_child_progress_and_keeps_error_lines(
    qt_app, monkeypatch
) -> None:
    """GUI 从子进程 stderr 解析进度行更新进度条，普通日志仍留给报错提示喵。"""
    from PySide6.QtCore import QProcess

    from bvr.gui.settings import GuiConfig
    from bvr.gui.window import Window
    from bvr.progress import ProgressEvent, encode_progress

    monkeypatch.setattr("bvr.gui.window.load_config", lambda: GuiConfig())
    window = Window()
    fake = FakeProcess()
    window.process = fake
    window._begin_progress("正在分解音轨…")

    first = ProgressEvent(
        "speech",
        "正在提取语音分轨",
        0.42,
        "正在用 SepFormer 分离说话人",
        busy=False,
    )
    busy = ProgressEvent(
        "speech",
        "正在提取语音分轨",
        0.42,
        "盲剥离 2/10",
        busy=True,
    )
    fake.stderr = (
        encode_progress(first)
        + "\n"
        + "sherpa-onnx: output_sample_rate: 44100\n"
        + encode_progress(busy)
        + "\n"
    ).encode("utf-8")
    window._drain_stderr()

    assert not window.progress_row.isHidden()
    assert window.progress_label.text() == "正在提取语音分轨 · 盲剥离 2/10"
    assert window.progress_meter.maximum() == 0  # 忙碌事件切到不确定进度动画
    assert window.progress_percent.text() == "42%"
    assert window._stderr_tail == ["sherpa-onnx: output_sample_rate: 44100"]
    # 重采样器日志只是普通 stderr，不能覆盖真正的失败提示。
    assert window._stderr_line("fallback") == "fallback"
    assert (
        window._failure_message("分解失败", 9, QProcess.ExitStatus.CrashExit)
        == "分解失败：子进程异常退出（退出码 9），可能因内存不足被系统终止"
    )
    window._stderr_tail.append("bvr.errors.ModelError: 真实错误")
    assert window._stderr_line("fallback") == "bvr.errors.ModelError: 真实错误"

    fake.stderr = encode_progress(first).encode("utf-8") + b"\n"
    window._drain_stderr()
    assert window.progress_meter.maximum() == 1000
    assert window.progress_meter.value() == 420
    assert window.progress_label.text() == (
        "正在提取语音分轨 · 正在用 SepFormer 分离说话人"
    )

    window._end_progress()
    assert window.progress_row.isHidden()
    assert not window.progress_timer.isActive()


@pytest.fixture
def qt_app(monkeypatch):
    """为 GUI 测试准备离屏 Qt 应用，并避免依赖真实显示设备喵。"""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    assert app is not None
    return app
