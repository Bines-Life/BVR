"""GUI 处理配置：本地持久化、加载与配置对话框喵。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from ..decomposer.config import SINGLE_MODES
from ..models import default_data_dir
from .timeline import button

# 分轨模式的界面文案与说明，顺序和 SINGLE_MODES 保持一致。
SINGLE_OPTIONS = (
    (
        "speech",
        "仅 speech",
        "只输出说话人轨和背景残差，关闭音乐分离与事件轨。适合会议、访谈和语音转写。",
    ),
    (
        "vocal",
        "仅 vocal",
        "只输出歌声轨 music.vocals，适合歌曲和演唱片段。",
    ),
    (
        "all",
        "全部（all）",
        "传统多视图工程：背景包含伴奏，伴奏与事件轨默认不参与混音。",
    ),
    (
        "remix",
        "独立混音轨（remix）",
        "对白、歌声、伴奏和其余背景可分别静音；不导出重复事件切片。需影视音乐模型与 PyTorch。",
    ),
)


@dataclass(frozen=True)
class GuiConfig:
    """GUI 处理配置：是否运行 ASR、是否开启 ITN，以及分轨输出模式喵。"""

    use_itn: bool = True
    asr: bool = True
    single: str = "all"
    mps: bool = False

    def __post_init__(self) -> None:
        """校验分轨模式，避免配置文件或调用方传入未知取值喵。"""
        if self.single not in SINGLE_MODES:
            raise ValueError(f"single 必须是 {'、'.join(SINGLE_MODES)}")


def config_path() -> Path:
    """返回 GUI 配置文件路径，跟随 `BVR_DATA_DIR` 与平台默认数据目录喵。"""
    return default_data_dir() / "gui_config.json"


def load_config(path: Path | str | None = None) -> GuiConfig:
    """读取配置；文件缺失、损坏或字段非法时逐项回退到默认值喵。"""
    target = Path(path) if path is not None else config_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return GuiConfig()
    if not isinstance(data, dict):
        return GuiConfig()
    use_itn = data.get("use_itn", True)
    asr = data.get("asr", True)
    single = data.get("single", "all")
    if type(use_itn) is not bool:
        use_itn = True
    if type(asr) is not bool:
        asr = True
    if not isinstance(single, str) or single not in SINGLE_MODES:
        single = "all"
    return GuiConfig(
        use_itn=use_itn, asr=asr, single=single, mps=data.get("mps") is True
    )


def save_config(config: GuiConfig, path: Path | str | None = None) -> Path:
    """把配置原子写入磁盘，返回实际写入路径喵。"""
    target = Path(path) if path is not None else config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "use_itn": config.use_itn,
        "asr": config.asr,
        "single": config.single,
        **({"mps": True} if config.mps else {}),
    }
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=".gui-config-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


class ConfigDialog(QDialog):
    """处理配置对话框：ASR、ITN 与分轨模式，带必要的文字说明喵。"""

    def __init__(
        self, config: GuiConfig | None = None, parent: QWidget | None = None
    ) -> None:
        """按 `config` 初始化控件，并让依赖项随勾选状态联动喵。"""
        super().__init__(parent)
        self.initial = config or GuiConfig()
        self.setObjectName("configDialog")
        self.setWindowTitle("处理配置")
        self.setModal(True)
        self.setMinimumWidth(540)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(14)

        title = QLabel("处理配置")
        title.setObjectName("panelTitle")
        layout.addWidget(title)
        intro = QLabel("配置保存在本地，下次打开界面继续沿用。")
        intro.setObjectName("fieldHint")
        layout.addWidget(intro)

        speech_box = QGroupBox("语音识别（asr / use_itn）")
        speech_layout = QVBoxLayout(speech_box)
        speech_layout.setSpacing(6)
        self.asr_check = QCheckBox("启用 ASR 转写")
        self.asr_check.setChecked(self.initial.asr)
        speech_layout.addWidget(self.asr_check)
        self.asr_hint = QLabel(
            "对 speech 轨运行 SenseVoice，生成逐轨字幕 timeline.asr.json。关闭后只做分轨。"
        )
        self.asr_hint.setObjectName("fieldHint")
        self.asr_hint.setWordWrap(True)
        self.asr_hint.setContentsMargins(24, 0, 0, 0)
        speech_layout.addWidget(self.asr_hint)
        self.vocal_note = QLabel(
            "仅 vocal 模式只输出歌声轨，没有 speech 轨，不会运行 ASR。"
        )
        self.vocal_note.setObjectName("fieldHint")
        self.vocal_note.setWordWrap(True)
        self.vocal_note.setContentsMargins(24, 0, 0, 0)
        speech_layout.addWidget(self.vocal_note)
        self.itn_check = QCheckBox("启用 ITN 文本规范化")
        self.itn_check.setChecked(self.initial.use_itn)
        speech_layout.addWidget(self.itn_check)
        self.itn_hint = QLabel(
            "逆文本正则化：规范数字、日期并补充标点。关闭后保留模型原始文本，仅在 ASR 开启时生效。"
        )
        self.itn_hint.setObjectName("fieldHint")
        self.itn_hint.setWordWrap(True)
        self.itn_hint.setContentsMargins(24, 0, 0, 0)
        speech_layout.addWidget(self.itn_hint)
        layout.addWidget(speech_box)

        single_box = QGroupBox("分轨模式（single）")
        single_layout = QVBoxLayout(single_box)
        single_layout.setSpacing(4)
        self.single_group = QButtonGroup(self)
        self.single_buttons: dict[str, QRadioButton] = {}
        for value, label, hint in SINGLE_OPTIONS:
            radio = QRadioButton(label)
            radio.setProperty("single", value)
            self.single_group.addButton(radio)
            self.single_buttons[value] = radio
            single_layout.addWidget(radio)
            hint_label = QLabel(hint)
            hint_label.setObjectName("fieldHint")
            hint_label.setWordWrap(True)
            hint_label.setContentsMargins(24, 0, 0, 8)
            single_layout.addWidget(hint_label)
            if value == self.initial.single:
                radio.setChecked(True)
        layout.addWidget(single_box)

        self.mps_check = QCheckBox("Apple GPU 加速多人分轨（MPS）")
        self.mps_check.setChecked(self.initial.mps)
        self.mps_check.setToolTip(
            "需要支持 MPS 的 Apple Silicon 和 PyTorch；不改变分离窗口或声纹复核规则。"
        )
        layout.addWidget(self.mps_check)
        note = QLabel("当前版本分轨后统一使用离线 ASR，暂不提供流式处理开关。")
        note.setObjectName("dialogNote")
        note.setWordWrap(True)
        layout.addWidget(note)

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = button("取消")
        cancel.clicked.connect(self.reject)
        save = button("保存")
        save.setObjectName("action")
        save.setDefault(True)
        save.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        layout.addLayout(buttons)

        self.asr_check.toggled.connect(lambda *_: self._sync_dependencies())
        self.single_group.buttonToggled.connect(lambda *_: self._sync_dependencies())
        self._sync_dependencies()

    def single_value(self) -> str:
        """返回当前选中的分轨模式喵。"""
        for value, radio in self.single_buttons.items():
            if radio.isChecked():
                return value
        return "all"

    def result_config(self) -> GuiConfig:
        """把当前控件状态收集成不可变配置喵。"""
        return GuiConfig(
            use_itn=self.itn_check.isChecked(),
            asr=self.asr_check.isChecked(),
            single=self.single_value(),
            mps=self.mps_check.isChecked(),
        )

    def _sync_dependencies(self) -> None:
        """vocal 模式没有 speech 轨，ASR 与 ITN 均不可用；关闭 ASR 时 ITN 置灰喵。"""
        vocal = self.single_value() == "vocal"
        self.asr_check.setEnabled(not vocal)
        self.asr_hint.setEnabled(not vocal)
        self.vocal_note.setVisible(vocal)
        itn_enabled = not vocal and self.asr_check.isChecked()
        self.itn_check.setEnabled(itn_enabled)
        self.itn_hint.setEnabled(itn_enabled)
