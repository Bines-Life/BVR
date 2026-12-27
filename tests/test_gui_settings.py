"""GUI 配置持久化、配置对话框与处理流程的回归测试喵。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_gui_config_round_trip_and_invalid_fallback(tmp_path) -> None:
    """配置能原子保存、原样读回，损坏或非法字段逐项回退默认值喵。"""
    from bvr.gui.settings import GuiConfig, config_path, load_config, save_config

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
    from bvr.gui.window import (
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
    window.session = SimpleNamespace(
        source=tmp_path / "input.wav", project=None, lanes=()
    )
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
    staged.mkdir()
    (staged / "timeline.json").write_text(
        json.dumps({"tracks": [{"kind": "master"}, {"kind": "speech"}]}),
        encoding="utf-8",
    )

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
    window.session = SimpleNamespace(
        source=tmp_path / "input.wav", project=None, lanes=()
    )
    opened: list[tuple[Path, bool]] = []
    monkeypatch.setattr(
        window,
        "open_path",
        lambda path, keep_input=False: opened.append((path, keep_input)),
    )

    window.decompose(tmp_path)
    staged = Path(window.stage.name) / "project"
    staged.mkdir()
    (staged / "timeline.json").write_text(
        json.dumps({"tracks": [{"kind": "master"}, {"kind": track_kind}]}),
        encoding="utf-8",
    )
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
    from bvr.timeline import TrackKind

    monkeypatch.setattr(
        "bvr.gui.window.load_config",
        lambda: GuiConfig(use_itn=True, asr=False, single="all"),
    )
    window = Window()
    fake = FakeProcess()
    window.process = fake
    project = tmp_path / "input.bvr"
    project.mkdir()
    window.session = SimpleNamespace(
        source=project / "timeline.json",
        project=project,
        lanes=(SimpleNamespace(kind=TrackKind.SPEECH),),
    )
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
