"""把重叠对白加伴奏与已知源波形对比，看看有没有把伴奏当成人声喵。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from stereo_dialogue import (
    E2,
    E3,
    H1,
    H2,
    H3,
    L1,
    L2,
    L3,
    MUSIC,
    RATE,
    Z1,
    Z2,
    pan,
    voice,
)
from stereo_sources import RAGTIME, SONG, verify

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.audio import load_audio
from bvr.evaluation.separation import permutation_metrics, si_sdr


def cases(src):
    """声像、延迟、音乐响度和时长各不相同的重叠场景，产出 (名字, 立体声混音, 参考语音, 伴奏) 喵。"""
    # 音乐电平、立体声平衡、人声延迟和录音时长都在变喵。
    for name, x, y, music, delay, duration, bed_level, positions in [
        ("center-waltz", L1, L2, MUSIC, 0, 5, 0.032, (0.7, -0.5, 0)),
        ("offset-ragtime", E3, E2, RAGTIME, 0.7, 8, 0.045, (-0.65, 0.65, 0.16)),
        ("chinese-waltz", Z1, Z2, MUSIC, 0.3, 5, 0.028, (0.6, -0.5, -0.05)),
        ("strong-ragtime", H2, H3, RAGTIME, 0.35, 6, 0.07, (-0.75, 0.55, 0.1)),
        ("holdout-ragtime", H1, L3, RAGTIME, 0.45, 7, 0.038, (-0.4, 0.78, 0.12)),
        ("same-position", L1, L2, MUSIC, 0, 5, 0.032, (0.1, 0.1, 0.1)),
    ]:
        a = voice(src, x, 0, 0.065)[: round(duration * RATE)]
        # 第二条语音晚 delay 秒开始，所以先截到更短的时长，再在左边补零点喵。
        b = voice(src, y, 0, 0.05)[: round((duration - delay) * RATE)]
        start = round(delay * RATE)
        n = max(len(a), len(b) + start)
        a = np.pad(a, (0, n - len(a)))
        b = np.pad(b, (start, n - start - len(b)))
        bed = voice(src, music, 5, bed_level)[:n]
        pa, pb, pm = positions
        # 三路按各自声像位置 pan 到立体声，再合并成混音喵。
        stereo = pan(a, b, pa, pb) + pan(bed, np.zeros_like(bed), pm, 0)
        yield name, stereo, [a, b], bed
        # 第一个场景额外再给一个下混成单声道的版本喵。
        if name == "center-waltz":
            yield (
                "mono-waltz",
                stereo.mean(axis=1, dtype=np.float64).astype(np.float32),
                [a, b],
                bed,
            )
    n = 5 * RATE
    a = voice(src, L1, 0, 0.065)[:n]
    b = voice(src, L2, 0, 0.05)[:n]
    m = voice(src, MUSIC, 5, 0.032)[:n]
    yield "one-with-music", pan(a, m, 0.6, -0.6), [a], m
    other = voice(src, L1, 6, 0.05)[:n]
    yield "overdub-one-identity", pan(a, other, 0.7, -0.5) + m[:, None], [a + other], m
    song = voice(src, SONG, 42, 0.06)[:n]
    yield "one-with-vocal-song", pan(a, song, 0.65, -0.25), [a], song
    # 重复段落配上连续伴奏，电平还会变；两半各自独立打分才能抓出局部换轨喵。
    left = np.concatenate((a, 0.85 * a, a))
    right = np.concatenate((b, b, 0.80 * b))
    long_bed = np.concatenate([voice(src, MUSIC, t, 0.032)[:n] for t in (5, 10, 15)])
    yield (
        "long-overlap",
        pan(left, right, 0.7, -0.5) + long_bed[:, None],
        [left, right],
        long_bed,
    )
    a = a.copy()
    b = b.copy()
    # 让两条语音只在 2.35~2.65 秒之间重叠，其余时间错开说话喵。
    a[round(2.35 * RATE) :] = 0
    b[: round(2.65 * RATE)] = 0
    yield "alternating", pan(a, b, 0.7, -0.5) + m[:, None], [a, b], m


def score(folder, project, refs, bed):
    """计算输出轨对参考轨的 SI-SDR、泄漏投影和重建误差，返回一条用例的指标字典喵。"""
    def audio(kind):
        """按轨道类型收集工程里对应输出轨的波形喵。"""
        return [
            load_audio(folder / t.file).samples
            for t in project.tracks
            if t.kind is kind
        ]

    speech = audio(TrackKind.SPEECH)
    bg = audio(TrackKind.BACKGROUND)
    music = audio(TrackKind.MUSIC)
    mix = sum(refs) + bed
    _, _, _, _, _, order = permutation_metrics(
        mix, speech, refs, compute_audio_metrics=False
    )

    def unwanted(signal, keep):
        """把信号投影到所有参考轨加伴奏上，返回每路能量相对目标路（keep）的分贝值喵。"""
        # 把所有干净参考一起做联合拟合，免得目标本身的天然相关性被误算成串扰。
        basis = np.column_stack([*refs, bed]).astype(float)
        c = np.linalg.lstsq(basis, signal, rcond=None)[0]
        e = c * c * (basis * basis).sum(axis=0)
        return [
            round(float(10 * np.log10(max(1e-12, v) / max(e[keep], 1e-12))), 2)
            for v in e
        ]

    # 语音、背景和歌声三类输出之和应当逼近原始混音，相对误差用来检查有没有漏能量喵。
    arr = speech + bg + audio(TrackKind.MUSIC_VOCALS)
    err = np.linalg.norm(mix - sum(arr)) / np.linalg.norm(mix)
    return {
        "speakers": len(speech),
        "oracle_speakers": len(refs),
        "verified_seconds": round(
            sum(
                b - a
                for a, b in project.metadata.get(
                    "music_first_verified_overlap_intervals", []
                )
            ),
            3,
        ),
        "si_sdr_per_half": [
            [
                round(si_sdr(chunk, target), 3)
                for chunk, target in zip(
                    np.array_split(speech[i], 2), np.array_split(ref, 2), strict=True
                )
            ]
            if i < len(speech)
            else None
            for i, ref in zip(order, refs, strict=True)
        ]
        if len(mix) >= 10 * RATE
        else None,
        "route": project.metadata["separation_route"],
        "speech_si_sdr": [
            round(si_sdr(speech[i], r), 3) if i < len(speech) else None
            for i, r in zip(order, refs, strict=True)
        ],
        "projections_db": [
            unwanted(speech[i], j) if i < len(speech) else None
            for j, i in enumerate(order)
        ],
        "music_si_sdr": round(si_sdr(music[0], bed), 3) if music else None,
        "background_si_sdr": round(si_sdr(bg[0], bed), 3) if bg else None,
        "background_projections_db": unwanted(bg[0], len(refs)) if bg else None,
        "relative_sum_error": round(float(err), 6),
    }


def main():
    """逐一运行音乐对白场景，把混音与参考盘下来再做分解，结果增量写进 report.json 喵。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--cases", nargs="+", help="run only these named cases")
    args = p.parse_args()
    verify(args.sources, music=True)
    args.output.mkdir(exist_ok=True, parents=True)
    if any(args.output.iterdir()):
        p.error("use an empty output directory")
    e = Decomposer(
        DecompositionConfig(num_threads=4, auto_download=False),
        models_dir=args.models_dir,
    )
    results = {}
    for name, mix, refs, bed in cases(args.sources):
        if args.cases and name not in args.cases:
            continue
        out = args.output / name
        out.mkdir()
        # 峰值超过 0.85 就整体等比缩小，避免写入 float WAV 时出现削波喵。
        scale = min(1, 0.85 / np.max(abs(mix)))
        mix = (mix * scale).astype("float32")
        refs = [a * scale for a in refs]
        bed = bed * scale
        for filename, snd in [
            ("mix", mix),
            ("bed", bed),
            *[(f"reference_{i + 1}", a) for i, a in enumerate(refs)],
        ]:
            sf.write(out / (filename + ".wav"), snd, RATE, subtype="FLOAT")
        project = e.decompose(out / "mix.wav", out / "project")
        results[name] = score(out / "project", project, refs, bed)
        print(name, results[name], flush=True)
        (args.output / "report.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
