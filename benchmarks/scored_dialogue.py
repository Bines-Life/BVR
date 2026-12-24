"""导出混音、参考轨和 BVR 实际跑出的未知人数轨，给离线评测用喵。"""

from __future__ import annotations

import json

import numpy as np
import soundfile as sf
from stereo_dialogue import RATE, run

from bvr import Decomposer, DecompositionConfig


def score_mixtures(
    scenes, out, models_dir, selected=None, *, refine_crowded_speech=False
):
    """逐个场景写入混音和参考轨，跑一遍分解后把结果累加进 report.json 喵。"""
    out.mkdir(parents=True, exist_ok=True)
    # 输出目录非空就拒绝，免得把上一次的报告冲掉喵。
    if any(out.iterdir()):
        raise ValueError("use an empty output directory")
    e = Decomposer(
        DecompositionConfig(
            auto_download=False,
            num_threads=4,
            refine_crowded_speech=refine_crowded_speech,
        ),
        models_dir=models_dir,
    )
    report = {}
    for name, mix, refs in scenes:
        if selected and name not in selected:
            continue
        f = out / name
        f.mkdir()
        # 峰值超过 0.85 就整体等比缩放，避免写 float WAV 时削波喵。
        scale = min(1.0, 0.85 / np.abs(mix).max())
        mix = (scale * mix).astype("float32")
        refs = [x * scale for x in refs]
        for label, x in [
            ("mix", mix),
            *[(f"speech_{i + 1}", r) for i, r in enumerate(refs)],
        ]:
            sf.write(f / (label + ".wav"), x, RATE, subtype="FLOAT")
        report[name] = {"expected": len(refs), **run(e, mix, f / "project", refs)}
        print(name, report[name], flush=True)
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
