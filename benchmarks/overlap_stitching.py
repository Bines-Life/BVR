"""离线复测 SepFormer 跨块轨道次序。第二块受控轮换仅改槽位，不改真实分离波形。

传入包含以下 LibriSpeech 文件的一个或多个目录。只在内存里混音和评分。
python benchmarks/overlap_stitching.py --models-dir ~/.cache/bvr/models \
    ~/.cache/bvr-eval/stereo-dialogue/sources ~/.cache/bvr-eval/band-attribution/holdout-sources
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from bvr.decomposer.audio_ops import _normalized_with_gain
from bvr.evaluation.separation import permutation_metrics
from bvr.separation import sepformer

SOURCES = (
    "3575-170457-0046.flac",
    "4507-16021-0031.flac",
    "1089-134691-0017.flac",
    "5142-36377-0025.flac",
    "7729-102255-0037.flac",
    "3575-170457-0017.flac",
)
CASES = ("01", "02", "12", "23", "34", "45", "012", "013", "234", "345")


def voice(roots, name):
    path = next((p / name for p in roots if (p / name).is_file()), None)
    if path is None:
        raise FileNotFoundError(name)
    x, rate = sf.read(path, dtype="float32")
    if rate != 16000 or x.ndim != 1 or len(x) < 11 * rate or not np.any(x):
        raise ValueError(f"需要至少 11 秒、非静音的 16 kHz 单声道语音：{path}")
    return (x / np.sqrt(np.mean(x**2)))[: 11 * rate]


def trial(separator, refs):
    """实跑两块模型，复用同一次推理，分别比较原顺序及人为轮换下的拼接。"""
    x, _ = _normalized_with_gain(sum(refs))
    rate = separator.sample_rate
    first = separator.separate(x[: 8 * rate])
    second = separator.separate(x[6 * rate :])
    scores = []
    for tail in (second, second[1:] + second[:1]):
        for align in (lambda left, right, n: right, sepformer._align_overlap):
            with (
                patch.object(separator, "_separate_direct", side_effect=[first, tail]),
                patch.object(sepformer, "_align_overlap", align),
            ):
                y = separator.separate(x)
            scores.append(
                permutation_metrics(x, y, list(refs), compute_audio_metrics=False)[0]
            )
    return scores


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    waves = [voice(args.sources, name) for name in SOURCES]
    separator = sepformer.SepFormerSeparator(args.models_dir / "sepformer_libri3mix")
    print("用例  原序直接拼接  原序对齐  轮换直接拼接  轮换对齐  (SI-SDR dB)")
    scores = []
    for case in CASES:
        refs = np.stack([waves[int(i)] for i in case])
        refs *= np.array([0.050, 0.043, 0.039][: len(refs)])[:, None]
        scores.append(trial(separator, refs))
        print(case, np.round(scores[-1], 2), flush=True)
    mean = np.average(scores, weights=[len(case) for case in CASES], axis=0)
    print("按人次加权平均", np.round(mean, 2))


if __name__ == "__main__":
    main()
