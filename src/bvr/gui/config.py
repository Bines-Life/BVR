"""桌面端处理配置及文件读写，可在未安装 Qt 时使用。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..decomposer.config import SINGLE_MODES
from ..models import default_data_dir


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
