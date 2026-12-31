"""在一个可复用的 Python 实例中完成分轨和逐轨转写。"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any

from .audio import AudioInput
from .decomposer import Decomposer, DecompositionConfig
from .errors import BvrError
from .models import default_models_dir


def _require_new_output(output: Path) -> None:
    # lstat 也能识别目标不存在的符号链接，不能把它当作可写的新路径。
    try:
        output.lstat()
    except FileNotFoundError:
        return
    raise BvrError(f"输出路径已存在，请指定新的工程目录：{output}")


class BVRPipeline:
    """复用分轨和 ASR 模型，按请求串行生成带字幕的完整工程。

    不传 config 时禁止下载。传入 DecompositionConfig 时，两阶段均遵循
    该配置的 auto_download（其默认值为 True）和 num_threads。
    """

    def __init__(
        self,
        config: DecompositionConfig | None = None,
        *,
        models_dir: Path | str | None = None,
        gallery_path: Path | str | None = None,
        language: str = "auto",
        use_itn: bool = True,
    ) -> None:
        from .asr import Transcriber
        from .asr.service import LANGUAGES

        if config is None:
            config = DecompositionConfig(auto_download=False)
        if config.overwrite:
            raise ValueError("BVRPipeline 只创建新工程，不支持 overwrite=True")
        if config.single == "vocal":
            raise ValueError("single='vocal' 不输出可供转写的 speech 轨道")
        if language not in LANGUAGES:
            raise ValueError(f"不支持的 ASR 语种：{language}")
        if not isinstance(use_itn, bool):
            raise TypeError("use_itn 必须是布尔值")

        root = (
            default_models_dir()
            if models_dir is None
            else Path(models_dir).expanduser()
        )
        self._lock = Lock()
        self._decomposer = Decomposer(
            config, models_dir=root, gallery_path=gallery_path
        )
        self._transcriber = Transcriber(
            models_dir=root,
            auto_download=config.auto_download,
            num_threads=config.num_threads,
            language=language,
            use_itn=use_itn,
            stream_semantic=False,
        )

    def process(
        self,
        source: AudioInput,
        output_dir: Path | str,
        *,
        source_name: str | None = None,
    ) -> dict[str, Any]:
        """从文件、编码字节、(PCM, 采样率) 或 AudioData 生成新工程。

        返回与 timeline.asr.json 一致的时间线。没有 speech 轨也会成功。
        输出路径已存在时抛出 BvrError。分轨或转写失败时清理本次暂存，
        原异常交给调用方处理。宿主应为各个任务分配独立的输出路径。
        """
        output = Path(output_dir).expanduser().absolute()
        # Decomposer 保存跨阶段的中间状态，不能让两个请求交错执行。
        with self._lock:
            _require_new_output(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            # 在同一文件系统中准备好整个工程，再一次性改名发布。
            with TemporaryDirectory(dir=output.parent, prefix=".bvr-") as temporary:
                staged = Path(temporary) / "project"
                self._decomposer.decompose(source, staged, source_name=source_name)
                timeline = self._transcriber.transcribe_project(staged)
                _require_new_output(output)
                try:
                    staged.rename(output)
                except OSError:
                    # 两个进程同时发布到同一路径时，把后到者的冲突统一为 BvrError。
                    _require_new_output(output)
                    raise
                return timeline
