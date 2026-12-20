"""Aligned spectrogram lanes, ruler, and transport icons."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..timeline import TrackKind
from .session import Lane

SIDEBAR = 158
ACCENT = "#a6ebc8"


@lru_cache(maxsize=32)
def icon(shape: str, color: str = "#d2dbd9") -> QIcon:
    pix = QPixmap(48, 48)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(2, 2)
    ink = QColor(color)
    p.setPen(
        QPen(
            ink,
            1.6,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
    )
    p.setBrush(ink)
    if shape == "play":
        p.drawPolygon(QPolygonF([QPointF(8, 5), QPointF(18, 12), QPointF(8, 19)]))
    elif shape == "pause":
        for x in (7, 14):
            p.drawRoundedRect(QRectF(x, 5, 3, 14), 1, 1)
    elif shape == "start":
        p.drawLine(5, 5, 5, 19)
        p.drawPolygon(QPolygonF([QPointF(17, 5), QPointF(7, 12), QPointF(17, 19)]))
    elif shape in ("mute", "sound"):
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(
            QPolygonF(
                [
                    QPointF(3, 10),
                    QPointF(7, 10),
                    QPointF(12, 6),
                    QPointF(12, 18),
                    QPointF(7, 14),
                    QPointF(3, 14),
                ]
            )
        )
        if shape == "mute":
            p.drawLine(16, 10, 21, 15)
            p.drawLine(21, 10, 16, 15)
        else:
            p.drawArc(QRectF(8, 7, 9, 10), -52 * 16, 104 * 16)
            p.drawArc(QRectF(5, 3, 16, 18), -48 * 16, 96 * 16)
    else:  # the BVR mark
        for x, h in zip((3, 7, 11, 15, 19), (6, 13, 20, 10, 5)):
            p.drawRoundedRect(QRectF(x, (24 - h) / 2, 1.7, h), 0.85, 0.85)
    p.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def button(
    label: str, shape: str | None = None, *, compact: bool = False
) -> QPushButton:
    result = QPushButton("" if compact else label)
    result.setAccessibleName(label)
    result.setToolTip(label)
    if shape:
        result.setIcon(icon(shape))
        result.setIconSize(QSize(16, 16))
    if compact:
        result.setObjectName("compact")
        result.setFixedSize(30, 25)
    result.setCursor(Qt.CursorShape.PointingHandCursor)
    return result


def clock(seconds: float, decimals: bool = False) -> str:
    millis = round(seconds * 1000)
    minutes, rest = divmod(millis, 60_000)
    result = f"{minutes:02d}:{rest // 1000:02d}"
    return result + f".{rest % 1000:03d}" if decimals else result


def ticks(seconds: float, width: int) -> list[tuple[float, float]]:
    if seconds <= 0:
        return []
    target = seconds / max(1, width // 94)
    scale = 10 ** math.floor(math.log10(target))
    step = next(n * scale for n in (1, 2, 5, 10) if n * scale >= target)
    return [
        (t * step / seconds * width, t * step) for t in range(int(seconds / step) + 1)
    ]


class TimeAxis(QWidget):
    seek = Signal(float)

    def __init__(self, seconds: float, image: QImage | None = None):
        super().__init__()
        self.seconds = seconds
        self.image = image
        self.fraction = 0.0
        self.strength = 1.0
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFixedHeight(76 if image is not None else 34)
        self.setAccessibleName("轨道时间轴" if image is not None else "时间标尺")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.seek.emit(
                max(0, min(1, event.position().x() / max(1, self.width() - 1)))
            )

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.seek.emit(
                max(0, min(1, event.position().x() / max(1, self.width() - 1)))
            )

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        w, h = self.width(), self.height()
        if self.image is not None:
            p.fillRect(self.rect(), QColor("#111718"))
            p.setOpacity(self.strength)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(self.rect(), self.image)
            p.setOpacity(1.0)
        for x, seconds in ticks(self.seconds, w):
            if self.image is None:
                p.setPen(QColor("#879795"))
                if x + 47 < w:
                    label = clock(seconds, self.seconds < 4)
                    p.drawText(int(x) + 4, h - 11, label)
                p.setPen(QColor("#48605a"))
                p.drawLine(int(x), h - 5, int(x), h)
            else:
                p.setPen(QColor(209, 227, 221, 28))
                p.drawLine(int(x), 0, int(x), h)
        cursor = round(self.fraction * (w - 1))
        p.fillRect(
            cursor, 0 if self.image is not None else h - 8, 2, h, QColor("#e6f6e8")
        )
        if self.image is None:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#e6f6e8"))
            p.drawPolygon(
                QPolygonF(
                    [
                        QPointF(cursor - 4, h - 8),
                        QPointF(cursor + 5, h - 8),
                        QPointF(cursor, h - 2),
                    ]
                )
            )


def lane_color(kind: TrackKind, index: int) -> QColor:
    if kind == TrackKind.SPEECH:
        return QColor(("#88bdf7", "#c7a9f5", "#edb781")[(index - 1) % 3])
    return QColor(
        {
            TrackKind.MASTER: ACCENT,
            TrackKind.BACKGROUND: "#d5b984",
            TrackKind.MUSIC: "#94bfeb",
            TrackKind.MUSIC_VOCALS: "#e6a4b8",
            TrackKind.ANIMAL: "#bed48c",
            TrackKind.ENVIRONMENT: "#7ac7ca",
        }.get(kind, "#acbbcd")
    )


class TrackRow(QFrame):
    def __init__(self, lane: Lane, index: int, seconds: float):
        super().__init__()
        self.tint = lane_color(lane.kind, index)
        spectrum = lane.spectrum
        h, w = spectrum.shape
        image = QImage(spectrum.data, w, h, w, QImage.Format.Format_Indexed8).copy()
        low = [20, 27, 29]
        high = [self.tint.red(), self.tint.green(), self.tint.blue()]
        red, green, blue = np.linspace(low, high, 256).round().astype(np.uint32).T
        image.setColorTable((0xFF000000 | (red << 16) | (green << 8) | blue).tolist())
        self.axis = TimeAxis(seconds, image)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        sidebar = QWidget()
        sidebar.setFixedWidth(SIDEBAR)
        left = QVBoxLayout(sidebar)
        left.setContentsMargins(13, 9, 8, 7)
        left.setSpacing(3)
        self.name = QLabel()
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        font = self.name.font()
        font.setWeight(QFont.Weight.DemiBold)
        self.name.setFont(font)
        self.name.setText(
            self.name.fontMetrics().elidedText(
                lane.name, Qt.TextElideMode.ElideRight, SIDEBAR - 24
            )
        )
        self.name.setToolTip(lane.name)
        left.addWidget(self.name)
        controls = QHBoxLayout()
        controls.setSpacing(4)
        self.audition = button("单独播放 " + lane.name, "play", compact=True)
        self.mute = button("静音 " + lane.name, "sound", compact=True)
        self.mute.setCheckable(True)
        controls.addWidget(self.audition)
        controls.addWidget(self.mute)
        controls.addStretch()
        left.addLayout(controls)
        layout.addWidget(sidebar)
        layout.addWidget(self.axis, 1)
        self.full_name = lane.name
        self._state: tuple[bool, ...] | None = None

    def refresh(
        self, fraction: float, playing: bool, active: bool, muted: bool, solo: bool
    ) -> None:
        state = (playing, active, muted, solo)
        changed = self._state != state
        if changed:
            self._state = state
            quiet = muted or (playing and not active)
            self.axis.strength = 1.0 if active else (0.36 if quiet else 0.94)
            background = "#25352f" if active else "#1b2123"
            self.setStyleSheet(
                f"TrackRow {{ background: {background}; border-radius: 4px; }}"
            )
            color = self.tint.name() if active else ("#8d9b99" if quiet else "#e2e8e5")
            self.name.setStyleSheet(f"color: {color}")
            self.mute.setChecked(muted)
            self.mute.setIcon(icon("mute" if muted else "sound"))
            self.audition.setIcon(icon("pause" if playing and solo else "play"))
            for control, verb in (
                (self.mute, "解除静音" if muted else "静音"),
                (
                    self.audition,
                    "暂停"
                    if playing and solo
                    else ("解除静音并试听" if muted else "单独播放"),
                ),
            ):
                control.setToolTip(verb + " " + self.full_name)
                control.setAccessibleName(control.toolTip())
        if changed or self.axis.fraction != fraction:
            self.axis.fraction = fraction
            self.axis.update()
