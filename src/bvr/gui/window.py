"""本地桌面试听工作台，用来打开输入音频或 BVR timeline 工程喵。"""

from __future__ import annotations

import errno
import sys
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
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..errors import BvrError
from .captions import CaptionEntry, CaptionPanel, SubtitleBar, build_caption_entries
from .playback import Monitor
from .session import Session, load_session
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
"""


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


class Window(QMainWindow):
    """主窗口：负责打开文件、展示频谱轨道、试听控制和后台分解工程喵。"""

    def __init__(self, models_dir: str | None = None):
        """搭好顶部栏、轨道区、底部播放条，并初始化监听器、子进程和定时器喵。

        `models_dir` 非空时会在分解命令里追加 `--models-dir`。
        """
        super().__init__()
        self.models_dir = models_dir
        self.monitor = Monitor()
        self.session: Session | None = None
        self.loader: Loader | None = None
        self.stage: TemporaryDirectory | None = None
        self.process = QProcess(self)
        self.process.finished.connect(self._decomposed)
        self.process.errorOccurred.connect(self._process_error)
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

        # 顶部栏：品牌、文件名、格式信息和两个操作按钮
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
        self.open_button = button("打开…")
        self.open_button.clicked.connect(self.choose_file)
        bar.addWidget(self.open_button)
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

    def _controls(self) -> None:
        """根据是否已加载会话、是否有后台任务，统一刷新各按钮的可见与可用状态喵。"""
        loaded = self.session is not None
        # 加载线程或分解子进程在跑时，禁止再触发新的打开/分解
        free = self.loader is None and self.stage is None
        self.open_button.setVisible(loaded)
        self.open_button.setEnabled(free)
        self.pick.setEnabled(free)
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

    def choose_file(self) -> None:
        """弹出文件选择框，选中后交给 `open_path`；后台忙时直接忽略喵。"""
        if self.loader or self.stage:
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
        if (
            not self.stage
            and not self.loader
            and len(urls) == 1
            and urls[0].isLocalFile()
        ):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        """把拖入文件转成路径打开，事件直接接受喵。"""
        self.open_path(Path(event.mimeData().urls()[0].toLocalFile()))
        event.acceptProposedAction()

    def open_path(self, path: Path, *, keep_input: bool = False) -> None:
        """启动后台 `Loader` 读取 `path`；`keep_input` 会一路传给 `_loaded` 决定是否保留输入轨状态喵。"""
        if self.loader or self.stage:
            return
        self.status("正在读取音轨…")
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
        session = loader.result
        if session is None:
            # 分解后重载失败时提示工程已经保存到哪儿，避免用户以为白干了
            detail = (
                f"工程已保存至 {loader.path}。{loader.error}"
                if keep_input
                else loader.error
            )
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
        if self.session is None or self.loader or self.stage:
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

    def decompose(self, parent: Path) -> None:
        """在 `parent` 下建隐藏的临时目录，起子进程跑 `bvr decompose` 喵。

        临时目录前缀 `.bvr-`，分解产物先写到其中的 `project` 子目录，完成后再改名为正式工程。
        """
        if self.session is None or self.stage or self.loader:
            return
        try:
            self.stage = TemporaryDirectory(prefix=".bvr-", dir=parent)
        except OSError as exc:
            self.status(str(exc), error=True)
            return
        args = [
            "-m",
            "bvr",
            "decompose",
            str(self.session.source),
            "--out",
            str(Path(self.stage.name) / "project"),
        ]
        if self.models_dir:
            args.extend(["--models-dir", self.models_dir])
        self.status("正在分解音轨…")
        self._controls()
        # 用当前解释器跑模块入口，确保和界面同一套依赖
        self.process.start(sys.executable, args)

    def _process_error(self, error: QProcess.ProcessError) -> None:
        """子进程启动失败时清理临时目录并提示错误喵。"""
        if error == QProcess.ProcessError.FailedToStart:
            self._clear_stage()
            self.status(self.process.errorString(), error=True)

    def _clear_stage(self) -> None:
        """清理并置空临时暂存目录，同时刷新按钮状态喵。"""
        if self.stage:
            self.stage.cleanup()
            self.stage = None
        self._controls()

    def _decomposed(self, code: int, exit_status: QProcess.ExitStatus) -> None:
        """分解子进程结束的回调：成功就把工程改名到最终位置并重新加载，失败则报错清场喵。"""
        if self.closing or self.stage is None or self.session is None:
            return
        if code or exit_status != QProcess.ExitStatus.NormalExit:
            # 只取 stderr 最后一行当提示，前面的堆栈太长了
            details = (
                bytes(self.process.readAllStandardError().data())
                .decode(errors="replace")
                .strip()
            )
            self.status(details.splitlines()[-1] if details else "分解失败", error=True)
            self._clear_stage()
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
            self.status(str(exc), error=True)
            self._clear_stage()
            return
        self._clear_stage()
        # keep_input=True 让重载后保留原输入轨的静音和播放位置
        self.open_path(target, keep_input=True)

    def closeEvent(self, event: QCloseEvent) -> None:
        """关窗时停定时器、停播放、杀子进程、清临时目录，并等加载线程收尾喵。"""
        self.closing = True
        self.timer.stop()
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
