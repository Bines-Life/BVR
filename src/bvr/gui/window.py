"""本地桌面试听工作台，用来打开输入音频或 BVR timeline 工程喵。"""

from __future__ import annotations

import errno
import json
import sys
import time
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import sounddevice as sd
from PySide6.QtCore import QProcess, Qt, QThread, QTimer, QUrl
from PySide6.QtGui import (
    QCloseEvent,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..errors import BvrError
from ..progress import ProgressEvent, decode_progress
from ..timeline import TrackKind
from .captions import CaptionEntry, CaptionPanel, SubtitleBar, build_caption_entries
from .playback import Monitor
from .session import Session, load_session
from .settings import ConfigDialog, GuiConfig, load_config, save_config
from .timeline import ACCENT, SIDEBAR, TimeAxis, TrackRow, button, clock, icon

# 整个工作台的 Qt 样式表，界面文案和配色都在这儿，别当成注释删了哦
STYLE = """
QWidget { color: #e1e8e5; font-family: Inter, 'PingFang SC', 'Microsoft YaHei', sans-serif; font-size: 13px; }
QMainWindow, QWidget#workbench, QScrollArea, QWidget#lanes { background: #151a1c; }
QFrame#top, QFrame#transport { background: #1b2123; }
QFrame#top { border-bottom: 1px solid #303839; }
QFrame#transport { border-top: 1px solid #303839; }
QLabel#brand { font-size: 18px; font-weight: 750; color: #e3f0e9; }
QLabel#fileName { font-weight: 600; }
QLabel#meta, QLabel#axisLabel, QLabel#duration { color: #95a29e; font-size: 12px; }
QLabel#axisLabel { font-weight: 600; }
QLabel#position, QLabel#duration { font-family: 'IBM Plex Mono', Menlo, Consolas, monospace; }
QLabel#position { font-size: 17px; }
QLabel#message { color: #c2d0c9; padding: 3px 22px; }
QLabel#error { color: #f2b39e; padding: 3px 22px; }
QFrame#progressRow { background: #182022; border-bottom: 1px solid #2a3334; }
QLabel#progressLabel { color: #d7e4de; }
QLabel#progressPercent, QLabel#progressElapsed { color: #95a29e; font-family: 'IBM Plex Mono', Menlo, Consolas, monospace; font-size: 12px; }
QProgressBar#progressMeter { background: #252f31; border: none; border-radius: 4px; }
QProgressBar#progressMeter::chunk { background: #a6ebc8; border-radius: 4px; }
QFrame#subtitle { background: #18211f; border-top: 1px solid #2c3836; }
QLabel#subtitleTime { color: #8fa5a0; font-size: 12px; font-family: 'IBM Plex Mono', Menlo, Consolas, monospace; }
QLabel#subtitleText { color: #f2f9f5; font-size: 15px; font-weight: 600; }
QPushButton { background: #293133; border: 1px solid #394344; border-radius: 6px; padding: 7px 13px; }
QPushButton:hover { background: #343f40; }
QPushButton:pressed, QPushButton:checked { background: #374640; }
QPushButton#action, QPushButton#mix { background: #a6ebc8; color: #12241b; border-color: #a6ebc8; font-weight: 600; }
QPushButton#action:hover, QPushButton#mix:hover { background: #c0f5da; }
QPushButton:disabled, QPushButton#mix:disabled, QPushButton#action:disabled { color: #89918e; background: #252c2d; border-color: #333d3c; }
QPushButton#compact { padding: 0; background: transparent; border: 1px solid transparent; border-radius: 4px; }
QPushButton#compact:hover { background: #35403f; }
QPushButton#compact:checked { background: #394240; border-color: #53615d; }
QPushButton:focus { border-color: #82cdaa; }
QFrame#drop { background: #191f21; border: 1px dashed #45524f; border-radius: 10px; }
QLabel#dropText { font-weight: 600; font-size: 17px; }
QSplitter#workSplitter::handle { background: #252f31; }
QFrame#captionPanel { background: #171e20; }
QLabel#panelTitle { font-size: 14px; font-weight: 700; color: #e3f0e9; }
QLabel#panelMeta, QLabel#panelHint { color: #8fa09b; font-size: 12px; }
QLabel#panelHint { font-size: 11px; }
QScrollArea#captionScroll, QScrollArea#captionScroll > QWidget > QWidget, QWidget#captionList { background: transparent; border: none; }
QFrame#captionRow { background: #1c2426; border: 1px solid #263032; border-radius: 7px; }
QFrame#captionRow:hover { background: #232e30; border-color: #364345; }
QFrame#captionRow[active="true"] { background: #22362f; border-color: #426b5c; }
QLabel#captionTime { color: #8fa5a0; font-size: 11px; font-family: 'IBM Plex Mono', Menlo, Consolas, monospace; }
QLabel#captionLane { font-size: 11px; font-weight: 600; }
QLabel#captionText { color: #dce6e1; font-size: 13px; }
QFrame#captionRow[active="true"] QLabel#captionText { color: #f4fbf7; }
QScrollBar:vertical { background: transparent; width: 8px; }
QScrollBar::handle:vertical { background: #44524e; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QDialog#configDialog { background: #151a1c; }
QGroupBox { border: 1px solid #303839; border-radius: 8px; margin-top: 10px; padding: 14px 12px 12px; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #c2d0c9; font-weight: 600; }
QCheckBox, QRadioButton { spacing: 8px; padding: 2px 0; }
QCheckBox:disabled, QRadioButton:disabled { color: #6f7a77; }
QLabel#fieldHint { color: #95a29e; font-size: 12px; }
QLabel#fieldHint:disabled { color: #66706d; }
QLabel#dialogNote { color: #8fa09b; font-size: 12px; }
"""


def decompose_command(
    source: Path,
    output: Path,
    single: str,
    models_dir: str | None = None,
    *,
    mps: bool = False,
) -> list[str]:
    """拼出 `bvr decompose` 子进程参数，GUI 与测试共用同一份规则喵。"""
    args = [
        "-m",
        "bvr",
        "decompose",
        str(source),
        "--out",
        str(output),
        "--single",
        single,
        "--progress",
    ]
    if mps:
        args.extend(["--separator-device", "mps"])
    if models_dir:
        args.extend(["--models-dir", models_dir])
    return args


def transcribe_command(
    project: Path, *, use_itn: bool, models_dir: str | None = None
) -> list[str]:
    """拼出 `bvr transcribe` 子进程参数，按配置决定是否关闭 ITN 喵。"""
    args = ["-m", "bvr", "transcribe", str(project), "--progress"]
    if models_dir:
        args.extend(["--models-dir", models_dir])
    if not use_itn:
        args.append("--no-itn")
    return args


def _project_has_speech(project: Path) -> bool:
    """检查工程时间线里是否有 speech 轨，用来跳过无意义的 ASR 子进程喵。"""
    try:
        manifest = json.loads((project / "timeline.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(manifest, dict):
        return False
    tracks = manifest.get("tracks")
    return isinstance(tracks, list) and any(
        isinstance(track, dict) and track.get("kind") == TrackKind.SPEECH.value
        for track in tracks
    )


class Loader(QThread):
    """后台线程：读取音频或工程并构建 `Session`，失败时把错误信息存在 `error` 里喵。"""

    def __init__(self, path: Path, rate: int):
        """记录要加载的 `path` 和目标监听采样率 `rate`，结果初始为空喵。"""
        super().__init__()
        self.path, self.rate = path, rate
        self.result: Session | None = None
        self.error = ""

    def run(self) -> None:
        """线程入口：调用 `load_session`，捕获常见异常并转成人类可读的错误字符串喵。"""
        try:
            self.result = load_session(self.path, self.rate)
        except (BvrError, OSError, ValueError, KeyError, TypeError, MemoryError) as exc:
            # 某些异常 str() 为空，退而用异常类名兜底
            self.error = str(exc) or type(exc).__name__


def _is_resampler_log(line: str) -> bool:
    """识别 sherpa-onnx 重采样器打印的常规信息，避免它覆盖真正的错误信息喵。"""
    markers = (
        "Creating a resampler",
        "in_sample_rate:",
        "output_sample_rate:",
        "offline-source-separation-impl.cc",
    )
    return any(marker in line for marker in markers)


class Window(QMainWindow):
    """主窗口：负责打开文件、展示频谱轨道、试听控制和后台分解工程喵。"""

    def __init__(self, models_dir: str | None = None):
        """搭好顶部栏、轨道区、底部播放条，并初始化监听器、子进程和定时器喵。

        `models_dir` 非空时会在分解命令里追加 `--models-dir`。
        """
        super().__init__()
        self.models_dir = models_dir
        self.config: GuiConfig = load_config()
        self.monitor = Monitor()
        self.session: Session | None = None
        self.loader: Loader | None = None
        self.stage: TemporaryDirectory | None = None
        self._task: str | None = None  # decompose / asr / rerun，区分子进程阶段
        self._pending_load_status: tuple[str, bool] | None = None
        self._task_started: float | None = None
        self._stderr_buffer = b""
        self._stderr_tail: list[str] = []
        self.process = QProcess(self)
        self.process.finished.connect(self._process_finished)
        self.process.errorOccurred.connect(self._process_error)
        self.process.readyReadStandardError.connect(self._drain_stderr)
        self.process.readyReadStandardOutput.connect(self._drain_stdout)
        self.rows: list[TrackRow] = []
        self.axis: TimeAxis | None = None
        self.entries: list[CaptionEntry] = []
        self.transcript: CaptionPanel | None = None
        self.closing = False  # 置 True 后所有异步回调都直接返回，避免关窗后还动控件
        self.setWindowTitle("BVR")
        self.setWindowIcon(icon("wave", ACCENT))
        self.setAcceptDrops(True)
        self.setMinimumSize(620, 375)
        self.resize(1180, 680)
        body = QWidget()
        body.setObjectName("workbench")
        body.setStyleSheet(STYLE)
        self.setCentralWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # 顶部栏：品牌、文件名、格式信息、配置和操作按钮
        header = QFrame()
        header.setObjectName("top")
        bar = QHBoxLayout(header)
        bar.setContentsMargins(20, 11, 20, 11)
        mark = QLabel()
        mark.setPixmap(icon("wave", ACCENT).pixmap(24, 24))
        bar.addWidget(mark)
        brand = QLabel("BVR")
        brand.setObjectName("brand")
        bar.addWidget(brand)
        bar.addSpacing(12)
        self.title = QLabel()
        self.title.setObjectName("fileName")
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        bar.addWidget(self.title, 1)
        self.meta = QLabel()
        self.meta.setObjectName("meta")
        bar.addWidget(self.meta)
        bar.addSpacing(8)
        self.config_button = button("配置")
        self.config_button.clicked.connect(self.open_config)
        bar.addWidget(self.config_button)
        self.open_button = button("打开…")
        self.open_button.clicked.connect(self.choose_file)
        bar.addWidget(self.open_button)
        self.asr_button = button("重跑 ASR")
        self.asr_button.clicked.connect(self.rerun_asr)
        self.asr_button.hide()
        bar.addWidget(self.asr_button)
        self.action = button("分解音轨")
        self.action.setObjectName("action")
        self.action.clicked.connect(self._action)
        bar.addWidget(self.action)
        layout.addWidget(header)

        self.message = QLabel()
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        self.message.hide()
        layout.addWidget(self.message)
        # 后台任务进度条：显示当前阶段、总体百分比和已用时间
        self.progress_row = QFrame()
        self.progress_row.setObjectName("progressRow")
        progress_layout = QHBoxLayout(self.progress_row)
        progress_layout.setContentsMargins(22, 4, 22, 8)
        progress_layout.setSpacing(10)
        self.progress_label = QLabel()
        self.progress_label.setObjectName("progressLabel")
        self.progress_label.setTextFormat(Qt.TextFormat.PlainText)
        progress_layout.addWidget(self.progress_label, 1)
        self.progress_meter = QProgressBar()
        self.progress_meter.setObjectName("progressMeter")
        self.progress_meter.setRange(0, 1000)
        self.progress_meter.setValue(0)
        self.progress_meter.setTextVisible(False)
        self.progress_meter.setFixedSize(240, 8)
        progress_layout.addWidget(self.progress_meter)
        self.progress_percent = QLabel()
        self.progress_percent.setObjectName("progressPercent")
        self.progress_percent.setFixedWidth(42)
        self.progress_percent.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        progress_layout.addWidget(self.progress_percent)
        self.progress_elapsed = QLabel("00:00")
        self.progress_elapsed.setObjectName("progressElapsed")
        progress_layout.addWidget(self.progress_elapsed)
        self.progress_row.hide()
        layout.addWidget(self.progress_row)
        self.progress_timer = QTimer(self)
        self.progress_timer.setInterval(250)
        self.progress_timer.timeout.connect(self._tick_progress)
        # 页面栈：第 0 页是空白拖放卡片，第 1 页是加载后的音轨列表
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        empty = QWidget()
        empty_layout = QVBoxLayout(empty)
        empty_layout.setContentsMargins(22, 22, 22, 22)
        card = QFrame()
        card.setObjectName("drop")
        inner = QVBoxLayout(card)
        inner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        inner.setSpacing(14)
        wave = QLabel()
        wave.setPixmap(icon("wave", ACCENT).pixmap(40, 40))
        inner.addWidget(wave, 0, Qt.AlignmentFlag.AlignCenter)
        prompt = QLabel("拖入音频或工程")
        prompt.setObjectName("dropText")
        inner.addWidget(prompt)
        self.pick = button("选择文件…")
        self.pick.clicked.connect(self.choose_file)
        inner.addWidget(self.pick, 0, Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(card)
        self.stack.addWidget(empty)
        self.track_scroll = QScrollArea()
        self.track_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.track_scroll.setWidgetResizable(True)
        # 左侧音轨区与右侧字幕列表用可拖动分隔条并排
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setObjectName("workSplitter")
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(1)
        self.splitter.addWidget(self.track_scroll)
        self.splitter.setStretchFactor(0, 1)
        self.stack.addWidget(self.splitter)

        # 实时字幕栏：只有会话带字幕时才显示，位于音轨区和底部播放条之间
        self.subtitle = SubtitleBar()
        self.subtitle.hide()
        layout.addWidget(self.subtitle)

        # 底部播放条：回到开头、输入/输出播放切换以及时间显示
        self.footer = QFrame()
        self.footer.setObjectName("transport")
        foot = QHBoxLayout(self.footer)
        foot.setContentsMargins(20, 12, 20, 12)
        rewind = button("回到开头", "start", compact=True)
        rewind.clicked.connect(lambda: self.seek(0))
        foot.addWidget(rewind)
        self.input_button = button("播放输入", "play")
        self.input_button.clicked.connect(lambda: self.toggle(0))
        foot.addWidget(self.input_button)
        self.mix = button("播放输出", "play")
        self.mix.setObjectName("mix")
        self.mix.clicked.connect(lambda: self.toggle(None))
        foot.addWidget(self.mix)
        foot.addStretch()
        self.position = QLabel()
        self.position.setObjectName("position")
        foot.addWidget(self.position)
        self.duration = QLabel()
        self.duration.setObjectName("duration")
        foot.addWidget(self.duration)
        layout.addWidget(self.footer)

        self._transport_state: tuple[bool, int | None] | None = None
        self.timer = QTimer(self)
        # 33 ms 约等于 30 fps，只在播放时刷新界面
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.refresh)
        # 空格键切换当前独奏轨的播放，Home 回开头，Ctrl+O 打开文件
        QShortcut(
            QKeySequence("Space"),
            self,
            lambda: self.toggle(self.monitor.solo),
        )
        QShortcut(QKeySequence("Home"), self, lambda: self.seek(0))
        QShortcut(QKeySequence.StandardKey.Open, self, self.choose_file)
        self._controls()

    @property
    def busy(self) -> bool:
        """加载线程或任意后台子进程在跑时返回 True 喵。"""
        return (
            self.loader is not None or self.stage is not None or self._task is not None
        )

    def _controls(self) -> None:
        """根据是否已加载会话、是否有后台任务，统一刷新各按钮的可见与可用状态喵。"""
        loaded = self.session is not None
        # 加载线程或分解子进程在跑时，禁止再触发新的打开/分解
        free = not self.busy
        self.config_button.setEnabled(free)
        self.open_button.setVisible(loaded)
        self.open_button.setEnabled(free)
        self.pick.setEnabled(free)
        project = getattr(self.session, "project", None)
        lanes = getattr(self.session, "lanes", ())
        has_speech = any(
            getattr(lane, "kind", None) is TrackKind.SPEECH for lane in lanes
        )
        self.asr_button.setVisible(project is not None and has_speech)
        self.asr_button.setEnabled(free and project is not None and has_speech)
        self.asr_button.setToolTip(
            "按当前 ITN 设置重新转写 speech 轨并刷新字幕（ITN："
            + ("开启" if self.config.use_itn else "关闭")
            + "）"
        )
        self.action.setVisible(loaded)
        self.action.setEnabled(free)
        self.footer.setVisible(loaded)
        # 只有分离出多条轨时“播放输出”才有意义
        self.mix.setEnabled(len(self.rows) > 1)

    def status(self, value: str = "", *, error: bool = False) -> None:
        """在顶部信息栏显示 `value`，`error=True` 时套用错误样式，空字符串则隐藏喵。"""
        self.message.setObjectName("error" if error else "message")
        # 改了 objectName 后要重新 polish，样式表才会生效
        self.message.style().polish(self.message)
        self.message.setText(value)
        self.message.setVisible(bool(value))

    def _begin_progress(self, label: str) -> None:
        """进入后台任务时显示进度条，初始为无法估算的忙碌动画喵。"""
        self._task_started = time.monotonic()
        self.message.hide()
        self.progress_row.show()
        self.progress_label.setText(label)
        self.progress_meter.setRange(0, 0)
        self.progress_percent.setText("")
        self.progress_elapsed.setText("00:00")
        self.progress_timer.start()

    def _apply_progress(self, event: ProgressEvent) -> None:
        """把子进程上报的进度事件画到进度条上喵。"""
        if self.progress_row.isHidden():
            self._begin_progress(event.label)
        text = event.label
        if event.detail:
            text += " · " + event.detail
        self.progress_label.setText(text)
        if event.busy or event.fraction is None:
            self.progress_meter.setRange(0, 0)
        else:
            self.progress_meter.setRange(0, 1000)
            self.progress_meter.setValue(round(event.fraction * 1000))
        self.progress_percent.setText(
            "" if event.fraction is None else f"{event.fraction * 100:.0f}%"
        )

    def _tick_progress(self) -> None:
        """定时刷新已用时间，让长时间单步推理也看得出仍在运行喵。"""
        if self._task_started is None:
            return
        minutes, seconds = divmod(int(time.monotonic() - self._task_started), 60)
        self.progress_elapsed.setText(f"{minutes:02d}:{seconds:02d}")

    def _end_progress(self) -> None:
        """任务结束时收起进度条并停掉计时器喵。"""
        self.progress_timer.stop()
        self._task_started = None
        self.progress_row.hide()

    def _reset_stderr(self) -> None:
        """开始新的子进程任务前清空 stderr 缓存，避免串上一次的报错喵。"""
        self._stderr_buffer = b""
        self._stderr_tail.clear()

    def _drain_stderr(self) -> None:
        """读取子进程 stderr，解析进度行，其余内容留作错误提示喵。"""
        if self.closing:
            return
        data = bytes(self.process.readAllStandardError().data())
        if not data:
            return
        self._stderr_buffer += data
        while b"\n" in self._stderr_buffer:
            raw, _, self._stderr_buffer = self._stderr_buffer.partition(b"\n")
            self._consume_stderr_line(
                raw.decode("utf-8", errors="replace").rstrip("\r")
            )

    def _drain_stdout(self) -> None:
        """持续读走子进程 stdout，避免长输出把管道写满喵。"""
        self.process.readAllStandardOutput()

    def _flush_stderr(self) -> None:
        """子进程结束时把最后一段没有换行的 stderr 也解析掉喵。"""
        self._drain_stderr()
        if self._stderr_buffer:
            line = self._stderr_buffer.decode("utf-8", errors="replace").rstrip("\r")
            self._stderr_buffer = b""
            self._consume_stderr_line(line)

    def _consume_stderr_line(self, line: str) -> None:
        """进度行转给进度条，普通 stderr 行保留最后 20 条用于报错喵。"""
        event = decode_progress(line)
        if event is not None:
            self._apply_progress(event)
            return
        text = line.strip()
        if text:
            self._stderr_tail.append(text)
            if len(self._stderr_tail) > 20:
                del self._stderr_tail[:-20]

    def choose_file(self) -> None:
        """弹出文件选择框，选中后交给 `open_path`；后台忙时直接忽略喵。"""
        if self.busy:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开音频或 timeline.json",
            "",
            "音频或工程 (*.wav *.flac *.mp3 *.m4a *.m4s *.aac *.ogg *.opus *.aif *.aiff *.mp4 *.mov *.mkv *.webm *.json);;所有文件 (*)",
        )
        if path:
            self.open_path(Path(path))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        """只在空闲且拖入单个本地文件时接受拖放，其他情况让事件作废喵。"""
        urls = event.mimeData().urls()
        if not self.busy and len(urls) == 1 and urls[0].isLocalFile():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        """把拖入文件转成路径打开，事件直接接受喵。"""
        self.open_path(Path(event.mimeData().urls()[0].toLocalFile()))
        event.acceptProposedAction()

    def open_path(self, path: Path, *, keep_input: bool = False) -> None:
        """启动后台 `Loader` 读取 `path`；`keep_input` 会一路传给 `_loaded` 决定是否保留输入轨状态喵。"""
        if self.busy:
            return
        self._begin_progress("正在读取音轨…")
        self.loader = Loader(path, self.monitor.rate)
        self.loader.finished.connect(lambda: self._loaded(keep_input))
        self._controls()
        self.loader.start()

    def _loaded(self, keep_input: bool) -> None:
        """加载线程结束后的回调：成功就构建轨道视图，失败则显示错误喵。"""
        loader = self.loader
        # 关窗途中或状态已被清掉，就别再碰控件
        if loader is None or self.closing:
            return
        self.loader = None
        loader.deleteLater()
        self._end_progress()
        session = loader.result
        if session is None:
            # 分解后重载失败时提示工程已经保存到哪儿，避免用户以为白干了
            detail = (
                f"工程已保存至 {loader.path}。{loader.error}"
                if keep_input
                else loader.error
            )
            pending = self._pending_load_status
            self._pending_load_status = None
            if pending is not None and pending[0]:
                detail = f"{pending[0]}；{detail}"
            self.status(detail, error=True)
            self._controls()
            return
        self.session = session
        self.entries = build_caption_entries(session)
        self.monitor.load(session.lanes, keep_input=keep_input)
        self.title.setText(session.name)
        self.title.setToolTip(str(session.source))
        self.setWindowTitle(session.name + " · BVR")
        meta = f"{session.rate / 1000:g} kHz  ·  {session.channels} ch"
        if self.entries:
            meta += f"  ·  {len(self.entries)} 条字幕"
        self.meta.setText(meta)
        # 已经打开工程时，主按钮变成“打开输出目录”；否则还是“分解音轨”
        self.action.setText("打开输出目录" if session.project else "分解音轨")
        self.action.setAccessibleName(self.action.text())
        self.action.setToolTip(str(session.project) if session.project else "分解音轨")
        self.status(
            "未检出输出音轨" if session.project and len(session.lanes) == 1 else ""
        )
        pending = self._pending_load_status
        self._pending_load_status = None
        if pending is not None and pending[0]:
            self.status(pending[0], error=pending[1])
        self._build_lanes()
        self.subtitle.set_entries(self.entries)
        self.subtitle.setVisible(bool(self.entries))
        self.stack.setCurrentWidget(self.splitter)
        self._controls()
        self.refresh()

    def _build_lanes(self) -> None:
        """根据当前 `session` 重建顶部标尺和每一条 `TrackRow`，并接好定位/试听/静音信号喵。"""
        assert self.session is not None
        seconds = self.monitor.length / self.monitor.rate
        pane = QWidget()
        pane.setObjectName("lanes")
        layout = QVBoxLayout(pane)
        layout.setSpacing(4)
        layout.setContentsMargins(20, 6, 20, 16)
        # 第一行是“音轨”标题 + 纯标尺，左侧宽度与 TrackRow 侧栏一致
        ruler = QHBoxLayout()
        ruler.setSpacing(0)
        label = QLabel("音轨")
        label.setObjectName("axisLabel")
        label.setContentsMargins(13, 0, 0, 0)
        label.setFixedWidth(SIDEBAR)
        ruler.addWidget(label)
        self.axis = TimeAxis(seconds)
        self.axis.seek.connect(self.seek)
        ruler.addWidget(self.axis, 1)
        layout.addLayout(ruler)
        self.rows = []
        for index, lane in enumerate(self.session.lanes):
            row = TrackRow(lane, index, seconds)
            row.axis.seek.connect(self.seek)
            # 用默认参数把 index 绑进 lambda，免得闭包全指向最后一个 index
            row.audition.clicked.connect(
                lambda _, i=index: self.toggle(i, audition=True)
            )
            row.mute.clicked.connect(lambda muted, i=index: self._mute(i, muted))
            layout.addWidget(row)
            self.rows.append(row)
        layout.addStretch()
        self.track_scroll.setWidget(pane)
        # 旧字幕面板随新会话重建，避免残留上一次打开的字幕
        if self.transcript is not None:
            self.transcript.setParent(None)
            self.transcript.deleteLater()
            self.transcript = None
        if self.entries:
            self.transcript = CaptionPanel(self.entries, seconds * 1000)
            self.transcript.seek.connect(self.seek)
            self.splitter.addWidget(self.transcript)
            self.splitter.setStretchFactor(1, 0)
            self.splitter.setSizes([max(360, self.width() - 344), 344])
        self.duration.setText("/ " + clock(seconds, True))

    def toggle(self, solo: int | None, *, audition: bool = False) -> None:
        """切换某条轨道的播放/暂停；同一目标正在播就暂停，否则切过去播喵。

        `audition=True` 表示点了单轨试听，会先解除该轨静音。播放失败只提示不崩溃。
        """
        if self.session is None:
            return
        try:
            if self.monitor.playing and self.monitor.solo == solo:
                self.monitor.pause()
            else:
                if audition and solo is not None:
                    self.monitor.mute(solo, False)
                self.monitor.play(solo)
        except (sd.PortAudioError, ValueError) as exc:
            self.status(f"无法播放：{exc}", error=True)
        self.refresh()

    def _mute(self, index: int, muted: bool) -> None:
        """切换指定轨道的静音状态并立刻刷新界面喵。"""
        self.monitor.mute(index, muted)
        self.refresh()

    def seek(self, fraction: float) -> None:
        """按比例定位监听播放位置并刷新界面喵。"""
        self.monitor.seek(fraction)
        self.refresh()

    def refresh(self) -> None:
        """定时刷新播放位置、各轨道高亮以及播放条按钮文字与图标喵。

        播放中会启动 33 ms 定时器；检测到已停止时停表并释放输出流。
        """
        playing, solo = self.monitor.playing, self.monitor.solo
        if playing and not self.timer.isActive():
            self.timer.start()
        elif not playing:
            self.timer.stop()
            self.monitor.pause()  # 播放耗尽后释放输出设备
        if not self.axis:
            return
        frame = self.monitor.frame
        fraction = frame / max(1, self.monitor.length)
        self.position.setText(clock(frame / self.monitor.rate, True))
        self.axis.fraction = fraction
        self.axis.update()
        # 字幕列表和实时字幕栏共用同一个播放头毫秒位置
        milliseconds = frame / self.monitor.rate * 1000
        if self.transcript is not None:
            self.transcript.set_time(milliseconds)
        self.subtitle.set_time(milliseconds)
        for index, row in enumerate(self.rows):
            # active 只有在“正在播且该轨有声”时才为真
            row.refresh(
                fraction,
                playing,
                playing and index in self.monitor.active,
                index in self.monitor.muted,
                index == solo,
            )
        # 播放状态或独奏目标变了才重设按钮文字和图标
        if self._transport_state != (playing, solo):
            self._transport_state = playing, solo
            for control, target, name in (
                (self.mix, None, "输出"),
                (self.input_button, 0, "输入"),
            ):
                on = playing and solo == target
                control.setText(("暂停" if on else "播放") + name)
                control.setAccessibleName(control.text())
                control.setToolTip(control.text())
                control.setIcon(
                    icon(
                        "pause" if on else "play",
                        "#16271d" if target is None else "#e1e8e5",
                    )
                )

    def _action(self) -> None:
        """主操作按钮：已打开工程时打开输出目录，否则选个父目录开始分解喵。"""
        if self.session is None or self.busy:
            return
        if self.session.project:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.session.project)))
            return
        # 默认定位到源文件所在目录，省得用户自己找
        parent = QFileDialog.getExistingDirectory(
            self, "选择工程保存位置", str(self.session.source.parent)
        )
        if parent:
            self.decompose(Path(parent))

    def open_config(self) -> None:
        """打开处理配置对话框，确认后保存到本地并立即用于下一次处理喵。"""
        if self.busy:
            return
        dialog = ConfigDialog(self.config, self)
        dialog.setStyleSheet(STYLE)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        config = dialog.result_config()
        try:
            save_config(config)
        except OSError as exc:
            self.status(f"配置保存失败：{exc}", error=True)
        else:
            self.status("配置已保存，将在下次分解或重跑 ASR 时生效")
        self.config = config
        self._controls()

    def rerun_asr(self) -> None:
        """对当前工程按最新 ITN 配置重新运行 ASR，完成后重载字幕喵。"""
        if self.session is None or self.session.project is None or self.busy:
            return
        self._start_asr(self.session.project, "rerun")

    def decompose(self, parent: Path) -> None:
        """在 `parent` 下建隐藏的临时目录，起子进程跑 `bvr decompose` 喵。

        临时目录前缀 `.bvr-`，分解产物先写到其中的 `project` 子目录，完成后再改名为正式工程。
        """
        if self.session is None or self.busy:
            return
        try:
            self.stage = TemporaryDirectory(prefix=".bvr-", dir=parent)
        except OSError as exc:
            self.status(str(exc), error=True)
            return
        args = decompose_command(
            self.session.source,
            Path(self.stage.name) / "project",
            self.config.single,
            self.models_dir,
            mps=self.config.mps,
        )
        self._task = "decompose"
        self._reset_stderr()
        self._begin_progress("正在分解音轨…")
        self._controls()
        # 用当前解释器跑模块入口，确保和界面同一套依赖
        self.process.start(sys.executable, args)

    def _start_asr(self, project: Path, task: str) -> None:
        """启动 ASR 子进程；`task` 区分首次分轨后的转写与已有工程的重跑喵。"""
        args = transcribe_command(
            project,
            use_itn=self.config.use_itn,
            models_dir=self.models_dir,
        )
        self._task = task
        self._reset_stderr()
        self._begin_progress("正在转写字幕…" if task == "asr" else "正在重新转写字幕…")
        self._controls()
        self.process.start(sys.executable, args)

    def _stderr_line(self, default: str) -> str:
        """取最后一条有诊断价值的 stderr；重采样器日志不当作错误提示喵。"""
        self._flush_stderr()
        for line in reversed(self._stderr_tail):
            if not _is_resampler_log(line):
                return line
        return default

    def _failure_message(
        self,
        default: str,
        code: int,
        exit_status: QProcess.ExitStatus,
    ) -> str:
        """把退出码、异常退出原因和最后一条有效 stderr 拼成可读的失败提示喵。"""
        detail = self._stderr_line("")
        if exit_status != QProcess.ExitStatus.NormalExit:
            reason = f"子进程异常退出（退出码 {code}）"
            if abs(code) in (9, 137):
                reason += "，可能因内存不足被系统终止"
            return f"{default}：{reason}" + (f"；{detail}" if detail else "")
        if detail:
            return detail
        return f"{default}（退出码 {code}）" if code else default

    def _process_error(self, error: QProcess.ProcessError) -> None:
        """子进程启动失败时清理临时目录并提示错误喵。"""
        if error != QProcess.ProcessError.FailedToStart:
            return
        self._flush_stderr()
        message = self.process.errorString()
        self._end_progress()
        if self._task == "asr":
            # 分轨已经成功，ASR 启动失败时保留并打开分轨工程，别让用户白等。
            self._finalize_staged_project(
                load_message=f"分轨已完成，但 ASR 启动失败：{message}",
                load_error=True,
            )
            return
        task = self._task
        self._task = None
        if task == "decompose":
            self._clear_stage()
        else:
            self._controls()
        self.status(message, error=True)

    def _clear_stage(self) -> None:
        """清理并置空临时暂存目录，同时刷新按钮状态喵。"""
        if self.stage:
            self.stage.cleanup()
            self.stage = None
        self._controls()

    def _process_finished(self, code: int, exit_status: QProcess.ExitStatus) -> None:
        """子进程结束回调：按阶段推进分轨、ASR 或重跑，并在成功后重载工程喵。"""
        if self.closing or self._task is None:
            return
        self._flush_stderr()
        task = self._task
        failed = bool(code) or exit_status != QProcess.ExitStatus.NormalExit
        if task == "decompose":
            if self.stage is None or self.session is None:
                self._task = None
                self._end_progress()
                self._controls()
                return
            if failed:
                message = self._failure_message("分解失败", code, exit_status)
                self._task = None
                self._end_progress()
                self._clear_stage()
                self.status(message, error=True)
                return
            staged = Path(self.stage.name) / "project"
            # 关闭 ASR、仅 vocal 模式或没有 speech 轨时跳过转写，直接交付分轨工程。
            if (
                self.config.asr
                and self.config.single != "vocal"
                and _project_has_speech(staged)
            ):
                self._start_asr(staged, "asr")
                return
            self._finalize_staged_project()
            return
        if task == "asr":
            if failed:
                message = self._failure_message("ASR 转写失败", code, exit_status)
                self._finalize_staged_project(
                    load_message=f"分轨已完成，但 ASR 转写失败：{message}",
                    load_error=True,
                )
            else:
                self._finalize_staged_project()
            return
        if task == "rerun":
            project = self.session.project if self.session is not None else None
            self._task = None
            if failed or project is None:
                self._end_progress()
                self._controls()
                self.status(
                    self._failure_message("ASR 转写失败", code, exit_status)
                    if failed
                    else "当前没有可重跑的工程",
                    error=True,
                )
                return
            self._pending_load_status = ("字幕已更新", False)
            self._end_progress()
            self.open_path(project, keep_input=True)

    def _finalize_staged_project(
        self, *, load_message: str = "", load_error: bool = False
    ) -> None:
        """把临时目录里的工程改名到最终位置并重载；失败时保留清晰错误提示喵。"""
        if self.stage is None or self.session is None:
            self._task = None
            self._end_progress()
            self._controls()
            return
        staged = Path(self.stage.name) / "project"
        base = self.session.source.stem + ".bvr"
        parent = staged.parent.parent
        try:
            # 从 <name>.bvr 开始递增后缀，找一个还不存在的名字
            for suffix in count(1):
                target = parent / (base if suffix == 1 else f"{base}-{suffix}")
                if target.exists() or target.is_symlink():
                    continue
                try:
                    staged.rename(target)
                except OSError as exc:
                    if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
                        continue  # 别的实例刚好抢先占了这个名字
                    raise
                break
        except OSError as exc:
            self._task = None
            self._end_progress()
            self._clear_stage()
            self.status(str(exc), error=True)
            return
        self._task = None
        self._clear_stage()
        self._pending_load_status = (load_message, load_error) if load_message else None
        # keep_input=True 让重载后保留原输入轨的静音和播放位置
        self._end_progress()
        self.open_path(target, keep_input=True)

    def closeEvent(self, event: QCloseEvent) -> None:
        """关窗时停定时器、停播放、杀子进程、清临时目录，并等加载线程收尾喵。"""
        self.closing = True
        self.timer.stop()
        self.progress_timer.stop()
        self.monitor.pause()
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()
            self.process.waitForFinished(-1)
        self._clear_stage()
        if self.loader:
            self.loader.wait()
        event.accept()


def run(path: Path | None, models_dir: str | None) -> int:
    """创建 QApplication 和主窗口，可选地直接打开 `path`，返回事件循环退出码喵。"""
    # 只传程序名，避免 Qt 去解析界面自己用不到的命令行参数
    app = QApplication(sys.argv[:1])
    app.setApplicationName("BVR")
    app.setStyle("Fusion")
    window = Window(models_dir)
    window.show()
    if path is not None:
        window.open_path(path)
    return app.exec()
