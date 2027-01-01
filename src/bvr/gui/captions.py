"""字幕列表与实时字幕栏：把时间轴里的 utterances 展示成可读、可定位的界面喵。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .session import Session
from .timeline import clock, lane_color


@dataclass(frozen=True)
class CaptionEntry:
    """字幕列表里的一条：来自哪条轨、什么颜色、起止毫秒和文本喵。"""

    lane: int
    lane_name: str
    color: str
    start_ms: int
    end_ms: int
    text: str


def build_caption_entries(session: Session) -> list[CaptionEntry]:
    """把会话里所有轨道的字幕摊平成按开始时间排序的列表喵。"""
    entries: list[CaptionEntry] = []
    for index, lane in enumerate(session.lanes):
        color = lane_color(lane.kind, index).name()
        for utterance in lane.utterances:
            entries.append(
                CaptionEntry(
                    lane=index,
                    lane_name=lane.name,
                    color=color,
                    start_ms=utterance.start_ms,
                    end_ms=utterance.end_ms,
                    text=utterance.text,
                )
            )
    entries.sort(key=lambda entry: (entry.start_ms, entry.end_ms, entry.lane))
    return entries


def active_indices(entries: Sequence[CaptionEntry], ms: float) -> tuple[int, ...]:
    """返回播放头毫秒位置 `ms` 命中的字幕下标，留 0.5 ms 容差防止取整抖动喵。"""
    return tuple(
        index
        for index, entry in enumerate(entries)
        if entry.start_ms <= ms + 0.5 < entry.end_ms
    )


def _repolish(widget: QWidget) -> None:
    """动态属性变化后重新套用样式表，让选中态立刻生效喵。"""
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


class CaptionRow(QFrame):
    """字幕列表里的一张卡片，点击时发出 `chosen(start_ms)` 喵。"""

    chosen = Signal(int)

    def __init__(self, entry: CaptionEntry, show_lane: bool):
        """按一条字幕搭出时间行、可选轨道名和自动换行的正文喵。"""
        super().__init__()
        self.entry = entry
        self.setObjectName("captionRow")
        self.setProperty("active", False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setToolTip(
            f"{clock(entry.start_ms / 1000, True)} – {clock(entry.end_ms / 1000, True)}\n"
            f"{entry.text}"
        )
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 8, 10, 9)
        row.setSpacing(8)
        self.accent = QFrame()
        self.accent.setFixedWidth(3)
        self.accent.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding
        )
        row.addWidget(self.accent)
        content = QVBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(3)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        self.time = QLabel(
            f"{clock(entry.start_ms / 1000, True)} – {clock(entry.end_ms / 1000, True)}"
        )
        self.time.setObjectName("captionTime")
        self.time.setTextFormat(Qt.TextFormat.PlainText)
        header.addWidget(self.time)
        self.lane: QLabel | None = None
        if show_lane:
            self.lane = QLabel(entry.lane_name)
            self.lane.setObjectName("captionLane")
            self.lane.setTextFormat(Qt.TextFormat.PlainText)
            self.lane.setStyleSheet(f"color: {entry.color};")
            header.addWidget(self.lane)
        header.addStretch()
        content.addLayout(header)
        self.text = QLabel(entry.text or "…")
        self.text.setObjectName("captionText")
        self.text.setTextFormat(Qt.TextFormat.PlainText)
        self.text.setWordWrap(True)
        content.addWidget(self.text)
        row.addLayout(content, 1)
        self._active: bool | None = None
        self.set_active(False)

    def set_active(self, active: bool) -> None:
        """切换高亮状态，只在状态真的变化时重设属性与样式喵。"""
        if self._active == active:
            return
        self._active = active
        self.setProperty("active", active)
        tint = QColor(self.entry.color)
        alpha = 255 if active else 110
        self.accent.setStyleSheet(
            f"background: rgba({tint.red()}, {tint.green()}, {tint.blue()}, {alpha});"
            " border-radius: 1px;"
        )
        _repolish(self)
        _repolish(self.time)
        _repolish(self.text)
        if self.lane is not None:
            _repolish(self.lane)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """左键点击时把字幕起点抛给列表，用来定位播放头喵。"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.chosen.emit(self.entry.start_ms)
        super().mousePressEvent(event)


class CaptionPanel(QFrame):
    """右侧字幕列表：按时间排序、跟随播放高亮，点击任意一条发出 `seek(fraction)` 喵。"""

    seek = Signal(float)

    def __init__(self, entries: Sequence[CaptionEntry], duration_ms: float):
        """建立标题栏和可滚动的字幕卡片列喵。"""
        super().__init__()
        self.entries = list(entries)
        self.duration_ms = max(1.0, duration_ms)
        self.setObjectName("captionPanel")
        self.setMinimumWidth(260)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = QWidget()
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(16, 12, 14, 8)
        header_layout.setSpacing(3)
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        title = QLabel("字幕")
        title.setObjectName("panelTitle")
        title_row.addWidget(title)
        title_row.addStretch()
        count = QLabel(f"{len(self.entries)} 条")
        count.setObjectName("panelMeta")
        title_row.addWidget(count)
        header_layout.addLayout(title_row)
        hint = QLabel("点击字幕定位播放头")
        hint.setObjectName("panelHint")
        header_layout.addWidget(hint)
        layout.addWidget(header)
        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("captionScroll")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        container = QWidget()
        container.setObjectName("captionList")
        column = QVBoxLayout(container)
        column.setContentsMargins(10, 2, 10, 12)
        column.setSpacing(6)
        show_lane = len({entry.lane for entry in self.entries}) > 1
        self.rows: list[CaptionRow] = []
        for entry in self.entries:
            row = CaptionRow(entry, show_lane)
            row.chosen.connect(self._choose)
            column.addWidget(row)
            self.rows.append(row)
        column.addStretch()
        self.scroll_area.setWidget(container)
        layout.addWidget(self.scroll_area, 1)
        self._active: tuple[int, ...] = ()
        self._last_scrolled: int | None = None

    def _choose(self, start_ms: int) -> None:
        """把字幕起点换算成 0~1 的时间轴比例喵。"""
        self.seek.emit(start_ms / self.duration_ms)

    def set_time(self, ms: float) -> None:
        """按播放头毫秒位置高亮命中的字幕，并滚动到第一条命中的卡片喵。"""
        active = active_indices(self.entries, ms)
        if active == self._active:
            return
        self._active = active
        for index, row in enumerate(self.rows):
            row.set_active(index in active)
        if active and active[0] != self._last_scrolled:
            self._last_scrolled = active[0]
            self.scroll_area.ensureWidgetVisible(self.rows[active[0]], 0, 48)
        elif not active:
            self._last_scrolled = None


class SubtitleBar(QFrame):
    """播放条上方的实时字幕栏，显示播放头所在的一条或多条字幕喵。"""

    def __init__(self) -> None:
        """建立左侧时间范围与右侧字幕正文，初始显示无字幕提示喵。"""
        super().__init__()
        self.setObjectName("subtitle")
        self.entries: list[CaptionEntry] = []
        self.show_lane = False
        layout = QHBoxLayout(self)
        layout.setContentsMargins(22, 9, 22, 9)
        layout.setSpacing(14)
        self.time = QLabel()
        self.time.setObjectName("subtitleTime")
        self.time.setTextFormat(Qt.TextFormat.PlainText)
        self.time.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.time, 0, Qt.AlignmentFlag.AlignTop)
        self.text = QLabel()
        self.text.setObjectName("subtitleText")
        self.text.setTextFormat(Qt.TextFormat.PlainText)
        self.text.setWordWrap(True)
        layout.addWidget(self.text, 1)
        self._active: tuple[int, ...] = ()
        self._show_placeholder()

    def set_entries(self, entries: Sequence[CaptionEntry]) -> None:
        """换上一批字幕；跨轨重叠时会在正文前标出轨道名喵。"""
        self.entries = list(entries)
        self.show_lane = len({entry.lane for entry in self.entries}) > 1
        self._active = ()
        self._show_placeholder()

    def _show_placeholder(self) -> None:
        """没有命中字幕时收起时间范围，正文给出浅色提示喵。"""
        self.time.setText("")
        self.time.hide()
        self.text.setText("此处没有字幕")
        self.text.setStyleSheet("color: #7f8f8b; font-weight: 400;")

    def set_time(self, ms: float) -> None:
        """按播放头毫秒位置刷新当前字幕文本与起止时间喵。"""
        active = active_indices(self.entries, ms)
        if active == self._active:
            return
        self._active = active
        if not active:
            self._show_placeholder()
            return
        chosen = [self.entries[index] for index in active]
        start = min(entry.start_ms for entry in chosen)
        end = max(entry.end_ms for entry in chosen)
        self.time.setText(f"{clock(start / 1000, True)} – {clock(end / 1000, True)}")
        self.time.show()
        if self.show_lane:
            lines = [f"{entry.lane_name}：{entry.text}" for entry in chosen]
        else:
            lines = [entry.text for entry in chosen]
        self.text.setStyleSheet("color: #f2f9f5; font-weight: 600;")
        self.text.setText("\n".join(lines))
