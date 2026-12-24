"""检查明亮的辅音会不会跟着自己的说话人走，而不会顺手把第四个声音也打包进去喵。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from edge_returns import first_return
from librimix_prefix import cases as recipes
from scipy.signal import butter, sosfiltfilt
from scored_dialogue import score_mixtures


def cases(sources, fetch=False):
    """产出固定配方的入侵者测试场景 `(名称, 混音, 参考轨)`，含 own-fricatives、extra-bright 等变体喵。"""
    # 读取固定配方的同时也会校验新增的两位朗读者的哈希喵。
    fresh = list(recipes(sources, fetch, batch="36-45"))
    prior = list(recipes(sources, fetch, batch="26-35"))
    for label, recipe, rows, outsider in (
        ("focus", "3mix-30", prior, "4446-2275-0035"),
        ("other", "3mix-36", fresh, "1188-133604-0005"),
    ):
        _, mix, refs = next(row for row in rows if row[0] == recipe)
        if label == "focus":
            end = first_return(refs)
            if end is None:
                raise ValueError(
                    "Expected a natural returning syllable in the focus mix"
                )
            mix, refs = mix[:end], [s[:end] for s in refs]
        # 所有变体都从同一份干净的基准输入出发，保证对比公平喵。
        gain = min(1.0, 0.85 / np.abs(mix).max())
        mix, refs = mix * gain, [s * gain for s in refs]
        voice, rate = sf.read(sources / (outsider + ".flac"), dtype="float32")
        if rate != 16000 or voice.ndim != 1 or len(voice) < len(mix):
            raise ValueError("Expected an aligned 16 kHz single-channel reader")
        start = (len(voice) - len(mix)) // 2
        voice = voice[start : start + len(mix)]
        yield label + "-clean", mix, refs
        if label == "focus":
            # 再保留一个独立的高频段朗读者，当作第四条参考轨喵。
            extra, _ = sf.read(sources / "1188-133604-0005.flac", dtype="float32")
            sos = butter(6, 4200, fs=rate, btype="highpass", output="sos")
            extra = sosfiltfilt(sos, extra)
            start = max(
                range(0, len(extra) - len(mix) + 1, rate // 10),
                key=lambda j: np.linalg.norm(extra[j : j + len(mix)]),
            )
            extra = extra[start : start + len(mix)].astype("float32")
            extra *= 0.14 * np.linalg.norm(mix) / np.linalg.norm(extra)
            yield "focus-extra-reader", mix + extra, [*refs, extra]
        for name, src, level, cutoff in (
            ("own-fricatives", refs[1], 0.14, 4100),
            ("extra-bright", voice, 0.17, 3550),
            ("extra-thin", voice, 0.09, 5000),
            ("extra-full", voice, 0.32, None),
        ):
            extra = src
            if cutoff is not None:
                filt = butter(6, cutoff, fs=rate, btype="highpass", output="sos")
                extra = sosfiltfilt(filt, src).astype("float32")
            extra = extra * (level * np.linalg.norm(mix) / np.linalg.norm(extra))
            targets = (
                [refs[0], refs[1] + extra, refs[2]]
                if name == "own-fricatives"
                else [*refs, extra]
            )
            yield label + "-" + name, mix + extra, targets

    for key, row, data in (
        ("time-context", "3mix-39", fresh),
        ("merged", "3mix-49", recipes(sources, fetch, batch="46-55")),
    ):
        _, mix, refs = next(s for s in data if s[0] == row)
        yield key, mix, refs


def intruder_gains(case, project=None):
    """用最小二乘把全部四个已知源联合拟合到每个提交的 WAV 上，背景也一并拟合喵。

    返回 `{track_id: 拟合增益}`，保留四位小数；参考数量不足四个或彼此不独立时直接报错。
    """
    project = project or case / "project"

    def read(path):
        """读入对齐好的单声道 16 kHz WAV，格式不对就报错。"""
        audio, rate = sf.read(path, dtype="float32")
        if rate != 16000 or audio.ndim != 1:
            raise ValueError(f"Expected an aligned mono 16 kHz WAV: {path}")
        return audio

    refs = np.stack([read(f) for f in sorted(case.glob("speech_*.wav"))], axis=1)
    if refs.shape[1] != 4:
        raise ValueError("An intruder mix needs four references")
    timeline = json.loads((project / "timeline.json").read_text(encoding="utf-8"))
    tracks = [t for t in timeline["tracks"] if t["kind"] != "master"]
    waves = np.stack([read(project / t["file"]) for t in tracks], axis=1)
    # 只看主混音以外导出的轨道，看看每一条实际混进了多少入侵者分量喵。
    fit, _, rank, _ = np.linalg.lstsq(refs.astype(float), waves, rcond=None)
    if rank != 4:
        raise ValueError("The four reference waveforms are not independent")
    return {
        t["track_id"]: round(float(g), 4) for t, g in zip(tracks, fit[-1], strict=True)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    score_mixtures(cases(args.sources, args.fetch), args.output, args.models_dir)
    # 汇总所有 `*-extra-*` 输出目录的拟合增益，写成单独的结果文件喵。
    gains = {d.name: intruder_gains(d) for d in sorted(args.output.glob("*-extra-*"))}
    (args.output / "intruder_gains.json").write_text(
        json.dumps(gains, indent=2) + chr(10), encoding="utf-8"
    )
