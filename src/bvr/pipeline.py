"""在一个可复用的 Python 实例中完成分轨和逐轨转写。"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from tempfile import mkdtemp
from threading import Lock
from typing import Any

from .audio import AudioInput
from .decomposer import Decomposer, DecompositionConfig
from .decomposer.publication import _publish_new
from .errors import BvrError
from .models import default_models_dir


def _require_new_output(output: Path) -> None:
    # lstat 也能识别目标不存在的符号链接，不能把它当作可写的新路径。
    try:
        output.lstat()
    except FileNotFoundError:
        return
    raise BvrError(f"输出路径已存在，请指定新的工程目录：{output}")


def _unchanged(
    path: Path,
    original: os.stat_result,
    *,
    follow: bool = False,
) -> bool:
    try:
        return os.path.samestat(original, path.stat(follow_symlinks=follow))
    except OSError:
        return False


def _cleanup(
    temporary: Path,
    temp_id: os.stat_result,
    project_id: os.stat_result | None,
    rendered: bool,
) -> None:
    # 已有目录模式的分轨器自行回滚。交接完成前只尝试删空目录，
    # 不能将未登记的文件或移动后同名的替代目录误认成本次产物。
    staged = temporary / "project"
    if _unchanged(temporary, temp_id):
        try:
            if project_id is not None and _unchanged(staged, project_id):
                if rendered:
                    shutil.rmtree(staged)
                else:
                    staged.rmdir()
            temporary.rmdir()
            return
        except OSError:
            pass
    logging.getLogger(__name__).warning(
        "暂存目录已更改或不可删除，跳过清理，请检查 %s", temporary
    )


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
        requested = Path(output_dir).expanduser().absolute()
        if not requested.name or requested.name == "..":
            raise BvrError(f"请指定新的工程目录：{requested}")
        if isinstance(source, (str, Path)):
            source = Path(source).expanduser().absolute()
        # Decomposer 保存跨阶段的中间状态，不能让两个请求交错执行。
        with self._lock:
            _require_new_output(requested)
            requested.parent.mkdir(parents=True, exist_ok=True)
            # 必须按文件系统语义解析链接和 ..，否则 tempfile 返回的词法路径
            # 可能指向另一个目录。最后一级保留原名，以便识别断链和已占用路径。
            parent = requested.parent.resolve(strict=True)
            parent_id = parent.lstat()
            output = parent / requested.name
            _require_new_output(output)
            temporary = Path(mkdtemp(dir=parent, prefix=".bvr-"))
            temp_id = temporary.lstat()
            staged = temporary / "project"
            project_id = None
            rendered = False
            try:
                staged.mkdir()
                project_id = staged.lstat()
                self._decomposer.decompose(source, staged, source_name=source_name)
                if not (
                    _unchanged(temporary, temp_id) and _unchanged(staged, project_id)
                ):
                    raise BvrError(f"暂存目录已更改：{temporary}")
                rendered = True
                timeline = self._transcriber.transcribe_project(staged)
                if not (
                    _unchanged(requested.parent, parent_id, follow=True)
                    and _unchanged(parent, parent_id)
                    and _unchanged(temporary, temp_id)
                    and _unchanged(staged, project_id)
                ):
                    raise BvrError(f"输出父目录或暂存工程已更改：{requested}")
                _require_new_output(output)
                try:
                    _publish_new(staged, output)
                except OSError:
                    # 两个进程同时发布到同一路径时，把后到者的冲突统一为 BvrError。
                    _require_new_output(output)
                    raise
                return timeline
            finally:
                _cleanup(temporary, temp_id, project_id, rendered)
