"""在中英真人朗读叠加 ESC-50 实录背景时评测分轨前的降噪。

运行 python benchmarks/noise_reduction.py BVR_TURNS ESC50_AUDIO
BVR_TURNS 指向已构建的 BVR-Turns，ESC50_AUDIO 指向本地 ESC-50/audio。
模型从 BVR_MODELS_DIR 或默认缓存加载。只测总人声与残差，不评测各说话人归属。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bvr import Decomposer, DecompositionConfig
from bvr.audio import load_audio
from bvr.decomposer.audio_ops import _normalized_with_gain
from bvr.decomposer.noise_reduction import reduce_background
from bvr.evaluation.separation import si_sdr

NOISE = {"rain": "5-181766-A-10.wav", "engine": "5-209992-A-44.wav"}


def cases(turns: Path, esc: Path):
    recordings = {key: load_audio(esc / file).samples for key, file in NOISE.items()}
    for language in ("ZH", "EN"):
        case = turns / "cases" / f"TURN-{language}-2-ORDINARY"
        # 第一人开头 2.75 秒和全段双人交替发言，各混入循环播放的 5 秒环境录音。
        single = load_audio(case / "ref-1.wav").samples[:44000]
        pair = load_audio(case / "mix.wav").samples
        for people, speech in enumerate((single, pair), 1):
            for label, audio in recordings.items():
                for snr in (5, 15):
                    bed = np.resize(audio, len(speech))
                    bed *= speech.std() / bed.std() * 10 ** (-snr / 20)
                    yield f"{language}{people}-{label}{snr}", speech, bed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("turns", type=Path)
    parser.add_argument("esc", type=Path)
    args = parser.parse_args()
    engine = Decomposer(
        DecompositionConfig(
            auto_download=False,
            single="speech",
            enable_blind_speaker_separation=False,
            enable_diarization=False,
            enable_target_extraction=False,
        )
    )
    rows = []
    print("case          active   input dB    speech dB   background dB")
    for name, speech, bed in cases(args.turns, args.esc):
        mix = speech + bed
        x, gain = _normalized_with_gain(mix)
        result = reduce_background(engine, x)
        # 未触发的样本也计入均值，保留原混音作为人声，空背景按 -60 dB 计。
        output = mix if result is None else result / gain
        row = (si_sdr(mix, speech), si_sdr(output, speech), si_sdr(mix - output, bed))
        print(f"{name:<14}{int(result is not None):>5}", *(f"{v:11.2f}" for v in row))
        rows.append(row)
    print(f"{'mean':<19}", *(f"{v:11.2f}" for v in np.mean(rows, axis=0)))


if __name__ == "__main__":
    main()
