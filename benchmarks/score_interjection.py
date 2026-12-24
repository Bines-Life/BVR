"""拿一条全局指派后的导出来衡量某位说话人，顺带检查他话轮外的声音喵。"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr.evaluation.separation import si_sdr


def score(case: Path, project: Path):
    """按 SI-SDR 把参考说话人和导出语音轨做最优一一匹配，返回每条参考轨的分数和越界能量占比喵。"""
    meta = json.loads((project / "timeline.json").read_text(encoding="utf-8"))
    mix, rate = sf.read(case / "mix.wav", dtype="float32")

    def read(path):
        """读一条和混音严格对齐的单声道音频，长度不符就报错喵。"""
        x, sr = sf.read(path, dtype="float32")
        if sr != rate or x.shape != (len(mix),):
            raise ValueError(f"Expected time-aligned mono audio: {path}")
        return x

    refs = [read(p) for p in sorted(case.glob("speech_*.wav"))]
    if not refs:
        raise ValueError("Expected at least one independent speech reference")
    tracks = [t for t in meta["tracks"] if t["kind"] == "speech"]
    waves = [read(project / t["file"]) for t in tracks]
    scores = np.array([[si_sdr(e, ref) for e in waves] for ref in refs])
    ids, slots = linear_sum_assignment(-scores)
    order = dict(zip(ids, slots, strict=True))
    rows = []
    for i, ref in enumerate(refs):
        # 统计范围包含参考说话人首尾活跃帧之间的自然停顿。
        # 参考只在导出之后使用，整段只有一次全局指派，不会逐帧换轨喵。
        width = max(1, round(0.01 * rate))
        power = np.mean(
            np.pad(ref, (0, -len(ref) % width)).reshape(-1, width) ** 2, axis=1
        )
        active = np.flatnonzero(
            power > max(10 ** (-55 / 10), power.max() * 10 ** (-35 / 10))
        )
        if i not in order or not len(active):
            rows.append(None)
            continue
        k = order[i]
        lo, hi = active[0] * width, min(len(ref), (active[-1] + 1) * width)
        z = waves[k].astype(float)
        # 活跃区间之前和之后的声音，就是这条轨“越界”的能量，分别算成占比喵。
        before, after = z[:lo], z[hi:]
        energy = float(z @ z)
        rows.append(
            {
                "track": tracks[k]["track_id"],
                "si_sdr": round(float(scores[i, k]), 3),
                "active_span": [lo / rate, hi / rate],
                "span_si_sdr": round(si_sdr(z[lo:hi], ref[lo:hi]), 3),
                "energy_before_pct": round(float(100 * (before @ before) / energy), 4)
                if energy
                else None,
                "energy_after_pct": round(float(100 * (after @ after) / energy), 4)
                if energy
                else None,
            }
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path)
    p.add_argument("project", type=Path)
    args = p.parse_args()
    print(json.dumps(score(args.case, args.project), indent=2))
