"""在同时说话的场景里评真实导出轨，全程只用一套全局指派喵。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from bvr.evaluation.separation import permutation_metrics, si_sdr


def score(folder: Path, project: Path | None = None) -> dict:
    """对至少两人的混音，按“同时活跃的人数”分组算出每条导出轨的 SI-SDR 喵。"""
    project = project or folder / "project"
    mix, rate = sf.read(folder / "mix.wav", dtype="float32", always_2d=True)
    mid = mix.mean(axis=1)

    def read(path):
        """读一条必须和混音中声道对齐的单声道参考或导出轨喵。"""
        x, sr = sf.read(path, dtype="float32")
        if sr != rate or x.shape != mid.shape:
            raise ValueError(f"Reference and export must be aligned mono WAVs: {path}")
        return x

    refs = [read(p) for p in sorted(folder.glob("speech_*.wav"))]
    if len(refs) < 2:
        raise ValueError("Expected at least two reference speakers")
    timeline = json.loads((project / "timeline.json").read_text(encoding="utf-8"))
    stems = [
        read(project / t["file"]) for t in timeline["tracks"] if t["kind"] == "speech"
    ]
    *_, order = permutation_metrics(mid, stems, refs, compute_audio_metrics=False)
    # 用 20 ms 帧能量判活跃：参考全静音时峰值也是 0，不能因此把静音判成活跃喵。
    width = max(1, round(0.02 * rate))
    padded = np.pad(refs, ((0, 0), (0, -len(mid) % width)))
    power = np.mean(padded.reshape(len(refs), -1, width) ** 2, axis=-1)
    # 活跃掩码是推理结束后才从干净参考算的，静音的朗读者峰值全零也不会被误判为活跃喵。
    on = power > np.maximum(
        10 ** (-55 / 10), power.max(axis=1, keepdims=True) * 10 ** (-35 / 10)
    )
    active = on.repeat(width, axis=1)[:, : len(mid)]
    result = {}
    for count in sorted({2, len(refs)}):
        # together 表示此刻至少 count 个人同时在说话，再要求这条参考自己也活跃喵。
        together = active.sum(axis=0) >= count
        scores = []
        for i, (ref, k) in enumerate(zip(refs, order, strict=True)):
            use = together & active[i]
            scores.append(
                round(si_sdr(stems[k][use], ref[use]), 3)
                if use.any() and k < len(stems)
                else None
            )
        result[f"at_least_{count}_active"] = {
            "seconds": round(float(together.sum()) / rate, 4),
            "si_sdr": scores,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case", type=Path, help="directory with mix.wav and speech_<n>.wav references"
    )
    parser.add_argument(
        "--project",
        type=Path,
        help="defaults to the project's directory inside the case",
    )
    args = parser.parse_args()
    print(json.dumps(score(args.case, args.project), indent=2))
