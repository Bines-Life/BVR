"""Local desktop workbench for input audio and BVR timeline projects."""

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
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..errors import BvrError
from .playback import Monitor
from .session import Session, load_session
from .timeline import ACCENT, SIDEBAR, TimeAxis, TrackRow, button, clock, icon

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
QScrollBar:vertical { background: transparent; width: 8px; }
QScrollBar::handle:vertical { background: #44524e; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""


class Loader(QThread):
    def __init__(self, path: Path, rate: int):
        super().__init__()
        self.path, self.rate = path, rate
        self.result: Session | None = None
        self.error = ""

    def run(self) -> None:
        try:
            self.result = load_session(self.path, self.rate)
        except (BvrError, OSError, ValueError, KeyError, TypeError, MemoryError) as exc:
            self.error = str(exc) or type(exc).__name__


class Window(QMainWindow):
    def __init__(self, models_dir: str | None = None):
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
        self.closing = False
        self.setWindowTitle("BVR")
        self.setWindowIcon(icon("wave", ACCENT))
        self.setAcceptDrops(True)
        self.setMinimumSize(620, 375)
        self.resize(1000, 620)
        body = QWidget()
        body.setObjectName("workbench")
        body.setStyleSheet(STYLE)
        self.setCentralWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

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
        self.stack.addWidget(self.track_scroll)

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
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.refresh)
        QShortcut(
            QKeySequence("Space"),
            self,
            lambda: self.toggle(self.monitor.solo),
        )
        QShortcut(QKeySequence("Home"), self, lambda: self.seek(0))
        QShortcut(QKeySequence.StandardKey.Open, self, self.choose_file)
        self._controls()

    def _controls(self) -> None:
        loaded = self.session is not None
        free = self.loader is None and self.stage is None
        self.open_button.setVisible(loaded)
        self.open_button.setEnabled(free)
        self.pick.setEnabled(free)
        self.action.setVisible(loaded)
        self.action.setEnabled(free)
        self.footer.setVisible(loaded)
        self.mix.setEnabled(len(self.rows) > 1)

    def status(self, value: str = "", *, error: bool = False) -> None:
        self.message.setObjectName("error" if error else "message")
        self.message.style().polish(self.message)
        self.message.setText(value)
        self.message.setVisible(bool(value))

    def choose_file(self) -> None:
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
        urls = event.mimeData().urls()
        if (
            not self.stage
            and not self.loader
            and len(urls) == 1
            and urls[0].isLocalFile()
        ):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        self.open_path(Path(event.mimeData().urls()[0].toLocalFile()))
        event.acceptProposedAction()

    def open_path(self, path: Path, *, keep_input: bool = False) -> None:
        if self.loader or self.stage:
            return
        self.status("正在读取音轨…")
        self.loader = Loader(path, self.monitor.rate)
        self.loader.finished.connect(lambda: self._loaded(keep_input))
        self._controls()
        self.loader.start()

    def _loaded(self, keep_input: bool) -> None:
        loader = self.loader
        if loader is None or self.closing:
            return
        self.loader = None
        loader.deleteLater()
        session = loader.result
        if session is None:
            detail = (
                f"工程已保存至 {loader.path}。{loader.error}"
                if keep_input
                else loader.error
            )
            self.status(detail, error=True)
            self._controls()
            return
        self.session = session
        self.monitor.load(session.lanes, keep_input=keep_input)
        self.title.setText(session.name)
        self.title.setToolTip(str(session.source))
        self.setWindowTitle(session.name + " · BVR")
        self.meta.setText(f"{session.rate / 1000:g} kHz  ·  {session.channels} ch")
        self.action.setText("打开输出目录" if session.project else "分解音轨")
        self.action.setAccessibleName(self.action.text())
        self.action.setToolTip(str(session.project) if session.project else "分解音轨")
        self.status(
            "未检出输出音轨" if session.project and len(session.lanes) == 1 else ""
        )
        self._build_lanes()
        self.stack.setCurrentWidget(self.track_scroll)
        self._controls()
        self.refresh()

    def _build_lanes(self) -> None:
        assert self.session is not None
        seconds = self.monitor.length / self.monitor.rate
        pane = QWidget()
        pane.setObjectName("lanes")
        layout = QVBoxLayout(pane)
        layout.setSpacing(4)
        layout.setContentsMargins(20, 6, 20, 16)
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
            row.audition.clicked.connect(
                lambda _, i=index: self.toggle(i, audition=True)
            )
            row.mute.clicked.connect(lambda muted, i=index: self._mute(i, muted))
            layout.addWidget(row)
            self.rows.append(row)
        layout.addStretch()
        self.track_scroll.setWidget(pane)
        self.duration.setText("/ " + clock(seconds, True))

    def toggle(self, solo: int | None, *, audition: bool = False) -> None:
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
        self.monitor.mute(index, muted)
        self.refresh()

    def seek(self, fraction: float) -> None:
        self.monitor.seek(fraction)
        self.refresh()

    def refresh(self) -> None:
        playing, solo = self.monitor.playing, self.monitor.solo
        if playing and not self.timer.isActive():
            self.timer.start()
        elif not playing:
            self.timer.stop()
            self.monitor.pause()  # release the output device once playback drains
        if not self.axis:
            return
        frame = self.monitor.frame
        fraction = frame / max(1, self.monitor.length)
        self.position.setText(clock(frame / self.monitor.rate, True))
        self.axis.fraction = fraction
        self.axis.update()
        for index, row in enumerate(self.rows):
            row.refresh(
                fraction,
                playing,
                playing and index in self.monitor.active,
                index in self.monitor.muted,
                index == solo,
            )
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
        if self.session is None or self.loader or self.stage:
            return
        if self.session.project:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.session.project)))
            return
        parent = QFileDialog.getExistingDirectory(
            self, "选择工程保存位置", str(self.session.source.parent)
        )
        if parent:
            self.decompose(Path(parent))

    def decompose(self, parent: Path) -> None:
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
        self.process.start(sys.executable, args)

    def _process_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._clear_stage()
            self.status(self.process.errorString(), error=True)

    def _clear_stage(self) -> None:
        if self.stage:
            self.stage.cleanup()
            self.stage = None
        self._controls()

    def _decomposed(self, code: int, exit_status: QProcess.ExitStatus) -> None:
        if self.closing or self.stage is None or self.session is None:
            return
        if code or exit_status != QProcess.ExitStatus.NormalExit:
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
            for suffix in count(1):
                target = parent / (base if suffix == 1 else f"{base}-{suffix}")
                if target.exists() or target.is_symlink():
                    continue
                try:
                    staged.rename(target)
                except OSError as exc:
                    if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
                        continue  # another instance just published this name
                    raise
                break
        except OSError as exc:
            self.status(str(exc), error=True)
            self._clear_stage()
            return
        self._clear_stage()
        self.open_path(target, keep_input=True)

    def closeEvent(self, event: QCloseEvent) -> None:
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
    app = QApplication(sys.argv[:1])
    app.setApplicationName("BVR")
    app.setStyle("Fusion")
    window = Window(models_dir)
    window.show()
    if path is not None:
        window.open_path(path)
    return app.exec()
