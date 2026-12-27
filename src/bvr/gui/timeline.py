"""对齐的频谱轨道、时间标尺和播放控制图标喵。"""

from __future__ import annotations

import math
from collections.abc import Sequence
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

from ..timeline import TrackKind, Utterance
from .session import Lane

# 左侧轨道信息栏的固定宽度（像素），标尺和轨道行都靠它对齐
SIDEBAR = 158
# 主强调色，用在母带轨和窗口图标上
ACCENT = "#a6ebc8"


@lru_cache(maxsize=32)
def icon(shape: str, color: str = "#d2dbd9") -> QIcon:
    """按 `shape` 和 `color` 现画一枚矢量风格图标，结果缓存复用喵。

    支持 `play`、`pause`、`start`、`mute`、`sound`，未知 shape 回退成 BVR 条纹标记。
    """
    pix = QPixmap(48, 48)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    # 画布按 2x 缩放绘制，配合下面的 devicePixelRatio 保证高分屏清晰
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
    else:  # 兜底图形就是 BVR 的五根高低条纹标记
        for x, h in zip((3, 7, 11, 15, 19), (6, 13, 20, 10, 5)):
            p.drawRoundedRect(QRectF(x, (24 - h) / 2, 1.7, h), 0.85, 0.85)
    p.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def button(
    label: str, shape: str | None = None, *, compact: bool = False
) -> QPushButton:
    """创建一个带无障碍名和 tooltip 的按钮，可选图标；`compact` 时只留图标并缩到 30x25 喵。

    界面文案用 `label`，图标由 `shape` 决定，`shape` 为空则只显示文字。
    """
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
    """把秒数格式化成 `mm:ss`，`decimals=True` 时附带三位毫秒 `mm:ss.mmm` 喵。"""
    millis = round(seconds * 1000)
    minutes, rest = divmod(millis, 60_000)
    result = f"{minutes:02d}:{rest // 1000:02d}"
    return result + f".{rest % 1000:03d}" if decimals else result


def ticks(seconds: float, width: int) -> list[tuple[float, float]]:
    """按像素 `width` 生成时间刻度，返回 `(像素 x, 秒数)` 列表喵。

    步长取 1/2/5/10 乘以 10 的幂，目标间距约 94 像素；`seconds <= 0` 时返回空列表。
    """
    if seconds <= 0:
        return []
    # 期望刻度间隔数：每 94 像素一格，至少 1 格
    target = seconds / max(1, width // 94)
    scale = 10 ** math.floor(math.log10(target))
    # 在 1/2/5/10 × scale 里选第一个不小于 target 的步长
    step = next(n * scale for n in (1, 2, 5, 10) if n * scale >= target)
    return [
        (t * step / seconds * width, t * step) for t in range(int(seconds / step) + 1)
    ]


class TimeAxis(QWidget):
    """时间标尺控件；给了 `image` 就附带频谱底图，否则只画刻度喵。

    点击或拖动时发出 `seek(fraction)`，比例已夹在 0~1。
    """

    seek = Signal(float)

    def __init__(
        self,
        seconds: float,
        image: QImage | None = None,
        captions: Sequence[Utterance] = (),
        tint: QColor | None = None,
    ):
        """记录总时长、可选频谱图和字幕，并按内容调整高度与无障碍名喵。"""
        super().__init__()
        self.seconds = seconds
        self.image = image
        self.captions = tuple(captions)
        self.tint = tint or QColor(ACCENT)
        self.fraction = 0.0
        self.strength = 1.0  # 频谱底图不透明度，由 TrackRow 根据状态调整
        # 频谱区高度固定，有字幕时在下方额外留一条窄带放字幕块
        self.base_height = 76 if image is not None else 34
        self.band_height = 18 if self.captions else 0
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFixedHeight(self.base_height + self.band_height)
        self.setAccessibleName(
            "轨道时间轴与字幕"
            if self.captions
            else ("轨道时间轴" if image is not None else "时间标尺")
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """左键按下时按点击位置发出 `seek` 信号喵。"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.seek.emit(
                max(0, min(1, event.position().x() / max(1, self.width() - 1)))
            )

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """按住左键拖动时持续发出 `seek` 信号，实现拖动定位喵。"""
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.seek.emit(
                max(0, min(1, event.position().x() / max(1, self.width() - 1)))
            )

    def paintEvent(self, event) -> None:
        """绘制频谱底图、时间刻度、字幕块以及当前位置的播放头喵。"""
        p = QPainter(self)
        w, h = self.width(), self.height()
        base = self.base_height
        if self.image is not None:
            # 有底图：先铺深色背景，再按 strength 叠加频谱图
            p.fillRect(self.rect(), QColor("#111718"))
            p.setOpacity(self.strength)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(QRectF(0, 0, w, base), self.image)
            p.setOpacity(1.0)
        if self.band_height:
            # 字幕窄带：和频谱区隔开，深色底上画字幕块
            p.fillRect(QRectF(0, base, w, self.band_height), QColor("#12191b"))
            p.setPen(QColor(209, 227, 221, 26))
            p.drawLine(0, base, w, base)
        for x, seconds in ticks(self.seconds, w):
            if self.image is None:
                # 纯标尺：画文字标签和短刻度线
                p.setPen(QColor("#879795"))
                # 右侧放不下标签就不画，避免文字被裁一半
                if x + 47 < w:
                    label = clock(seconds, self.seconds < 4)
                    p.drawText(int(x) + 4, h - 11, label)
                p.setPen(QColor("#48605a"))
                p.drawLine(int(x), h - 5, int(x), h)
            else:
                # 带底图：只画贯穿全高的淡色竖线
                p.setPen(QColor(209, 227, 221, 28))
                p.drawLine(int(x), 0, int(x), base)
        if self.band_height and self.captions:
            self._paint_captions(p, w, base)
        # 播放头：按 fraction 换算到像素位置，纯标尺还要多画一个三角指示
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

    def _paint_captions(self, p: QPainter, width: int, base: int) -> None:
        """在频谱下方窄带里画字幕块，播放头所在的那条高亮并罩住对应频谱喵。"""
        if self.seconds <= 0:
            return
        now_ms = self.fraction * self.seconds * 1000
        top = base + 3
        height = self.band_height - 6
        tint = self.tint
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(self.font())
        font.setPixelSize(10)
        p.setFont(font)
        metrics = p.fontMetrics()
        for utterance in self.captions:
            x0 = round(utterance.start_ms / 1000 / self.seconds * (width - 1))
            x1 = round(utterance.end_ms / 1000 / self.seconds * (width - 1))
            x0 = max(0, min(width - 1, x0))
            x1 = max(x0 + 2, min(width, x1))
            active = utterance.start_ms <= now_ms + 0.5 < utterance.end_ms
            if active and self.image is not None:
                # 当前字幕区间用半透明主题色罩住频谱，播放时一眼能看到归属
                p.fillRect(
                    QRectF(x0, 0, x1 - x0, base),
                    QColor(tint.red(), tint.green(), tint.blue(), 46),
                )
            rect = QRectF(x0, top, max(2, x1 - x0), height)
            if active:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(tint.red(), tint.green(), tint.blue(), 238))
                p.drawRoundedRect(rect, 3, 3)
                p.setPen(QColor("#0e1716"))
            else:
                p.setPen(QPen(QColor(tint.red(), tint.green(), tint.blue(), 150), 1))
                p.setBrush(QColor(18, 25, 27, 170))
                p.drawRoundedRect(rect, 3, 3)
                p.setPen(QColor(tint.red(), tint.green(), tint.blue(), 220))
            text_width = rect.width() - 8
            if text_width >= 44:
                text = metrics.elidedText(
                    utterance.text, Qt.TextElideMode.ElideRight, int(text_width)
                )
                p.drawText(
                    rect.adjusted(4, 0, -4, 0),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    text,
                )
        p.restore()


def lane_color(kind: TrackKind, index: int) -> QColor:
    """给轨道类型配一个主题色；说话人轨轮流用三种颜色区分不同说话人喵。"""
    if kind == TrackKind.SPEECH:
        # index 从 1 开始，减 1 后对 3 取模循环配色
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
    """单条轨道行：左侧名字与试听/静音按钮，右侧带频谱底图的时间轴喵。"""

    def __init__(self, lane: Lane, index: int, seconds: float):
        """把 lane 的频谱数组包装成带配色表的 QImage，并搭好左右布局喵。"""
        super().__init__()
        self.tint = lane_color(lane.kind, index)
        spectrum = lane.spectrum
        h, w = spectrum.shape
        # 直接引用 numpy 内存构造图像，copy() 一份免得底层数组被回收
        image = QImage(spectrum.data, w, h, w, QImage.Format.Format_Indexed8).copy()
        # 索引 0~255 从深底色渐变到轨道主题色，形成索引色查找表
        low = [20, 27, 29]
        high = [self.tint.red(), self.tint.green(), self.tint.blue()]
        red, green, blue = np.linspace(low, high, 256).round().astype(np.uint32).T
        image.setColorTable((0xFF000000 | (red << 16) | (green << 8) | blue).tolist())
        self.axis = TimeAxis(seconds, image, lane.utterances, self.tint)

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
        # 名字过长时右侧省略，宽度按侧栏宽度预留边距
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
        # 缓存上一次的视觉状态，状态没变就不用重刷样式表
        self._state: tuple[bool, ...] | None = None

    def refresh(
        self, fraction: float, playing: bool, active: bool, muted: bool, solo: bool
    ) -> None:
        """刷新播放头位置和轨道高亮样式，只在状态变化时才重设控件属性喵。

        `active` 表示这一轨此刻确实有声；`playing` 和 `solo` 决定试听按钮显示播放还是暂停图标。
        """
        state = (playing, active, muted, solo)
        changed = self._state != state
        if changed:
            self._state = state
            # 被静音，或正在播但这一轨没出声，都算“安静”
            quiet = muted or (playing and not active)
            # 底图亮度：活跃最亮，安静最暗，其余略暗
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
            # 同步静音按钮和试听按钮的 tooltip 与无障碍名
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
        # 播放头比例变了才触发重绘
        if changed or self.axis.fraction != fraction:
            self.axis.fraction = fraction
            self.axis.update()
