"""桌面端处理配置及文件读写，可在未安装 Qt 时使用。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from .._paths import absolute_path, io_path, raw_path, resolve_directory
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


def _requested(path: Path | str | None) -> Path:
    try:
        raw = config_path() if path is None else path
        if os.path.basename(raw) in ("", ".", "..") or "\0" in os.fspath(raw):
            raise OSError("配置路径必须包含文件名")
        return raw_path(raw)
    except (RuntimeError, ValueError) as exc:
        raise OSError(f"无效的配置路径：{exc}") from exc


def load_config(path: Path | str | None = None) -> GuiConfig:
    """读取配置；文件缺失、损坏或字段非法时逐项回退到默认值喵。"""
    try:
        target = io_path(absolute_path(_requested(path)))
        if not target.is_file():
            return GuiConfig()
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, RuntimeError, ValueError):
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
    requested = _requested(path)
    try:
        # tempfile 会先按字面折叠 ..。在创建目录和临时文件前固定实际父级，
        # 保留末级文件名，替换时不跟随该文件自身的软链接。
        alias = absolute_path(requested).parent
        parent = resolve_directory(alias)
        target = parent / requested.name
    except (RuntimeError, ValueError) as exc:
        raise OSError(f"无效的配置目录：{exc}") from exc
    parent.mkdir(parents=True, exist_ok=True)
    parent_id = parent.stat()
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
            temporary_id = os.fstat(stream.fileno())
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        if (
            not os.path.samestat(parent_id, parent.lstat())
            or not os.path.samestat(parent_id, io_path(alias).stat())
            or not os.path.samestat(temporary_id, temporary.lstat())
        ):
            raise OSError("保存配置期间目录或临时文件已更改")
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            try:
                if os.path.samestat(temporary_id, temporary.lstat()):
                    temporary.unlink()
            except FileNotFoundError:
                pass
    return target if ".." in requested.parts else requested
