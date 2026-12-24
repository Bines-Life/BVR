"""把离线的两输出 WHAMR 权重和每条能听到的房间参考比比看喵。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bvr.audio import load_audio
from bvr.decomposer.speech_projection import project_speech
from bvr.evaluation.separation import permutation_metrics, si_sdr
from bvr.separation import SepFormerSeparator


class RoomSeparator(SepFormerSeparator):
    """固定为两路输出的房间分离器子类，只是把 num_sources 钉死喵。"""

    num_sources = 2


def main():
    """加载 WHAMR 权重，对每个用例分别评原始分离和混音投影两路结果喵。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "model_dir", type=Path, help="pinned speechbrain/sepformer-whamr checkpoint"
    )
    p.add_argument(
        "cases",
        type=Path,
        nargs="+",
        help="benchmark case folders with mix.wav and two speech_N.wav references",
    )
    args = p.parse_args()
    import torch

    torch.set_num_threads(3)
    model = RoomSeparator(args.model_dir)
    for case in args.cases:
        ref_files = sorted(case.glob("speech_*.wav"))
        if len(ref_files) != 2:
            p.error(f"expected a two-speaker reference case: {case}")
        mix = load_audio(case / "mix.wav").samples
        z = np.stack(model.separate(mix))
        # 先对两路输出做最小二乘缩放让它们能重建混音，再分别按“原样”和“投影到说话人”打分喵。
        gain = np.linalg.lstsq(z.T, mix, rcond=None)[0]
        raw = list(z * gain[:, None])
        wet = project_speech(mix, raw, 16000)
        refs = [load_audio(f).samples for f in ref_files]
        scores = {}
        for label, stems in [("raw", raw), ("mixture_projection", wet)]:
            *_, order = permutation_metrics(
                mix, stems, refs, compute_audio_metrics=False
            )
            scores[label] = [
                round(si_sdr(stems[i], t), 2) for i, t in zip(order, refs, strict=True)
            ]
        print(json.dumps({"case": str(case), **scores}))


if __name__ == "__main__":
    main()
