"""用固定的两路/三路 WSJ0-Mix 模型做无参考渲染，顺便产出评测基线工程喵。

模型权重按固定 revision 下载并逐个校验 SHA-256，杂鱼主人别想着换别的版本鱼目混珠。
"""

import hashlib
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from .._paths import io_path, resolve_directory
from ..audio import load_audio
from ..errors import ModelChecksumError, ModelUnavailableError
from ..separation.sepformer import SepFormerSeparator
from ..timeline import RenderMode, TimelineClip, TimelineProject, Track, TrackKind

# 模型路数 → (Hugging Face 固定 revision, 各资产文件的 SHA-256 校验值)
_MODELS = {
    2: (
        "3a2826343a10e2d2e8a75f79aeab5ff3a2473531",
        {
            "hyperparams.yaml": "939c86a8d36c52ae148859de34a3e7b984f4b576213957bdba09462cc88168bf",
            "encoder.ckpt": "3139bb880b29ea77ae8a168b8f2ad6e8eb5c2c0904289676c223d0e93cd2a35d",
            "decoder.ckpt": "abea1a2d41151331b4c36071d1b3205aed940a189721f008b12a703e9c63e7e4",
            "masknet.ckpt": "57dd5f49bf21c5a2101bb4e46648d05d34d517a59e26f0b06646d0bebe8214c7",
        },
    ),
    3: (
        "21e78b44a378092c34fff32ba8e788a73584f474",
        {
            "hyperparams.yaml": "1cef976e5e365e2c473b21a1feac33d0b027e940cee01c8b2978881c89c9fb50",
            "encoder.ckpt": "afdabc2f213c6391002088c0faade7253f62c1ad910c58b3c42a3147f3421451",
            "decoder.ckpt": "4744290ae39cee1c011bbb33e437ccf7b5b94c6c3b70fef595b6b7d53c32b0b7",
            "masknet.ckpt": "7c11786f74723c8e7021f6c9769057724c5e6833d1ed0f09fc935adfcb8a0078",
        },
    ),
}


class _TwoSourceSeparator(SepFormerSeparator):
    """两路输出的 SepFormer，只需把 `num_sources` 固定成 2 喵。"""

    num_sources = 2


def _separator(sources: int, checkpoint: Path | None) -> SepFormerSeparator:
    """按 `sources` 取对应模型并做完整性校验，返回可用的分离器实例喵。

    `checkpoint` 为 None 时从 Hugging Face 下载固定 revision；校验失败抛 `ModelChecksumError`，
    没装 `speechbrain` 时抛 `ModelUnavailableError`。
    """
    revision, digests = _MODELS[sources]
    if find_spec("speechbrain") is None:
        raise ModelUnavailableError("WSJ0-Mix 需要安装 bvr[sepformer]")
    if checkpoint is None:
        from huggingface_hub import snapshot_download

        # 只拉校验清单里列出的文件，顺便把 revision 钉死
        checkpoint = Path(
            snapshot_download(
                f"speechbrain/sepformer-wsj0{sources}mix",
                revision=revision,
                allow_patterns=list(digests),
            )
        )
    # 逐个文件核对 SHA-256，内容对不上就拒绝加载
    for name, expected in digests.items():
        with (checkpoint / name).open("rb") as asset:
            if hashlib.file_digest(asset, "sha256").hexdigest() != expected:
                raise ModelChecksumError(f"WSJ0-Mix 模型校验失败：{name}")
    return (_TwoSourceSeparator if sources == 2 else SepFormerSeparator)(checkpoint)


def export_wsj0mix(
    source: Path, output: Path, *, sources: int, checkpoint: Path | None = None
) -> TimelineProject:
    """用 WSJ0-Mix 模型把 `source` 拆成 2/3 路，写成 BVR 工程目录到 `output` 并返回 timeline 喵。

    `output` 必须是空目录或不存在；母带轨保持原始混合，其余为 `speech.speaker_xx` 分离轨。
    写入先落临时目录再整体 rename，避免留下半成品工程。
    """
    if sources not in _MODELS:
        raise ValueError("WSJ0-Mix 需要指定 2 或 3 路输出")
    if output.name in ("", ".."):
        raise ValueError("请选择有名称的工程目录")
    # 暂存与发布使用同一父目录，避免 TemporaryDirectory 再次按字面折叠 ..。
    output = resolve_directory(output.parent) / output.name
    # 目标已存在且非空（或不是目录）就不覆盖，别乱动别人的东西
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"请选择空的工程目录：{output}")
    model_name = f"sepformer-wsj0{sources}mix"
    rate = SepFormerSeparator.sample_rate
    mix = load_audio(source, target_rate=rate).samples
    separator = _separator(
        sources, io_path(checkpoint) if checkpoint is not None else None
    )
    channels = np.stack(separator.separate(mix))
    # 只用混合信号自身拟合模型输出的增益和极性，不依赖任何干净参考
    gains = np.linalg.lstsq(channels.T.astype(np.float64), mix, rcond=1e-5)[0]
    channels *= gains[:, None]
    # 整体缩放到不超过 0.99，给写入留出峰值余量
    channels *= min(1.0, 0.99 / max(1e-12, float(np.max(np.abs(channels)))))
    duration = round(1000 * len(mix) / rate)
    output.parent.mkdir(parents=True, exist_ok=True)
    # 先在 output 同级的临时目录里写完整工程，最后再 rename 到目标位置
    with TemporaryDirectory(dir=output.parent) as staging:
        project = Path(staging) / "project"
        project.mkdir()
        tracks = []
        # index 0 是原始混合母带，后面依次是各路分离结果
        for index, samples in enumerate((mix, *channels)):
            master = index == 0
            key = "master" if master else f"speech.speaker_{index:02}"
            path = key + ".wav"
            # 母带用 24-bit PCM，分离轨用浮点，省得量化损失又被算进评测
            sf.write(
                project / path, samples, rate, subtype="PCM_24" if master else "FLOAT"
            )
            # 母带记作 ORIGINAL_MASTER 且不挂模型；分离轨记作 SEPARATED_STEM 并登记来源模型
            tracks.append(
                Track(
                    track_id=key,
                    kind=TrackKind.MASTER if master else TrackKind.SPEECH,
                    label=key,
                    file=path,
                    sample_rate=rate,
                    channels=1,
                    duration_ms=duration,
                    render_mode=RenderMode.ORIGINAL_MASTER
                    if master
                    else RenderMode.SEPARATED_STEM,
                    clips=(TimelineClip(0, duration),),
                    models=() if master else (model_name,),
                )
            )
        timeline = TimelineProject(
            source_name=source.name,
            duration_ms=duration,
            sample_rate=rate,
            tracks=tuple(tracks),
            models=(model_name,),
            metadata={
                "model_revision": _MODELS[sources][0],
                # 打个标记，方便下游认出这是无参考的评测基线工程
                "evaluation_baseline": True,
            },
        )
        (project / "timeline.json").write_text(
            json.dumps(timeline.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        # Windows 上无法把目录 rename 到一个已存在的空目录，所以先删空目录
        if output.is_dir():
            output.rmdir()
        project.rename(output)
    return timeline
