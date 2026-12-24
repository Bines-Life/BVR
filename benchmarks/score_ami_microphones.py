"""把导出的说话人对上对应的 AMI 头戴麦，每段音频只做一次全局指派喵。"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from ami_meeting_trials import GROUPS, excerpts
from ami_microphone_refs import RATE, read_microphones
from scipy.optimize import linear_sum_assignment
from scipy.signal import correlate

from bvr.evaluation import si_sdr


def shift(x, lag):
    """把信号整体平移 lag 个采样：正数右移补零，负数左移喵。"""
    out = np.zeros_like(x)
    if lag > 0:
        out[lag:] = x[:-lag]
    elif lag < 0:
        out[:lag] = x[-lag:]
    else:
        out[:] = x
    return out


def microphone_scores(mix, waves, people, microphones):
    """校验头戴麦能解释混音后，求每条输出轨与每个说话人参考的最佳一一匹配和 SI-SDR 喵。"""
    ids = sorted(microphones)
    result = {"microphone_ids": ids, "expected_ids": people}
    # 两个公开 AMI 版本标注的说话人不一定一致，多一个头戴麦不能悄悄丢掉，缺一个参考也不能硬打分喵。
    if set(ids) != set(people):
        return {**result, "usable": False, "reason": "speaker lists differ"}
    raw = np.stack([microphones[k][0] for k in ids])
    valid = np.stack([microphones[k][1] for k in ids])
    aligned = []
    masks = []
    lags = []
    corr = []
    for y, on in zip(raw, valid, strict=True):
        # 只用这个人独唱（没有别人同时在说）的片段当互相关 cue，避免串音干扰对齐喵。
        alone = on & (valid.sum(0) == 1)
        cue = y * alone
        n = len(mix) - 1
        # 只允许 ±3 ms 的偏移，超出就说明头戴麦和混音不是同一份对齐录音喵。
        radius = round(0.003 * RATE)
        if alone.sum() < 0.20 * RATE or np.linalg.norm(cue) < 1e-6:
            return {**result, "usable": False, "reason": "insufficient solo reference"}
        lag = int(
            np.argmax(
                correlate(mix, cue, mode="full", method="fft")[
                    n - radius : n + radius + 1
                ]
            )
            - radius
        )
        a = shift(y, lag)
        pos = shift(alone, lag)
        u, v = mix[pos], a[pos]
        # 对齐后独唱片段里混音和头戴麦的相关系数，太低就说明这个麦对不上混音喵。
        corr.append(float((u @ v) / max(1e-12, np.linalg.norm(u) * np.linalg.norm(v))))
        aligned.append(a)
        masks.append(shift(on, lag))
        lags.append(lag)
    # 用所有头戴麦线性组合去还原混音：相关性 <0.85、增益非正、秩不足或重建 <10 dB 都判不可用喵。
    y = np.stack(aligned)
    masks = np.stack(masks)
    gains, _, rank, _ = np.linalg.lstsq(y.T.astype(float), mix, rcond=None)
    reconstruction = si_sdr(gains @ y, mix)
    result.update(lags=lags, solo_correlation=corr, mix_sdr=reconstruction)
    if rank != len(y) or min(corr) < 0.85 or min(gains) <= 0 or reconstruction < 10:
        return {
            **result,
            "usable": False,
            "reason": "reference headsets do not explain the mix reliably",
        }
    mat = np.array([[si_sdr(w, r) for w in waves] for r in y])
    i, j = linear_sum_assignment(-mat)
    # 同时至少两人有声的帧才算重叠区，用来单独看重叠时的 SI-SDR 喵。
    overlap = masks.sum(0) >= 2
    people_scores = {k: None for k in ids}
    for a, b in zip(i, j, strict=True):
        use = masks[a] & overlap
        people_scores[ids[a]] = {
            "track_index": int(b),
            "si_sdr": float(mat[a, b]),
            "overlap_si_sdr": si_sdr(waves[b][use], y[a, use])
            if use.sum() >= 0.10 * RATE
            else None,
        }
    return {
        **result,
        "usable": True,
        "overlap_seconds": float(overlap.sum() / RATE),
        "people": people_scores,
    }


def main():
    """读混合分片、工程时间线和 IHM 头戴麦录音，按组别算出逐人的匹配分数喵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mixed_shard", type=Path)
    parser.add_argument("projects", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("ihm_shards", nargs="+", type=Path)
    parser.add_argument(
        "--group", choices=("original", "additional"), default="original"
    )
    args = parser.parse_args()
    cases = list(excerpts(args.mixed_shard, group=args.group))
    starts = GROUPS[args.group]
    keys = ("single", "turns", "duet", "three")
    bounds = {}
    # 从用例名 "meeting-kind" 反查它在会议里排第几种，再定位该片段的起止范围喵。
    for name, x, _, _ in cases:
        meeting, kind = name.rsplit("-", 1)
        bounds[name] = (meeting, starts[meeting][keys.index(kind)], len(x))
    refs = read_microphones(args.ihm_shards, bounds)
    report = {}
    for name, x, _, people in cases:
        folder = args.projects / name
        timeline = json.loads((folder / "timeline.json").read_text(encoding="utf-8"))
        tracks = [row for row in timeline["tracks"] if row["kind"] == "speech"]
        waves = []
        for track in tracks:
            wave, rate = sf.read(folder / track["file"], dtype="float32")
            # 导出轨必须和混音严格同长度同采样率，否则后面帧级比较没有意义喵。
            if wave.shape != x.shape or rate != RATE:
                raise ValueError(f"unaligned output: {name}/{track['file']}")
            waves.append(wave)
        report[name] = {
            **microphone_scores(x, waves, people, refs[name]),
            "tracks": [row["track_id"] for row in tracks],
        }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
