"""居中的普通话对白配中文 KTV 伴奏，干净的参考素材不准喂给 BVR 喵。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from mandarin_extra_pairs import EXTRA_PAIRS, EXTRA_SOURCES
from mandarin_fragments import check_sources

RATE = 16000
# MIR-1K 原始采样地址（数据集镜像已固定到某个提交）喵。
MIR = "https://huggingface.co/datasets/AnhP/Mir-1k-use-DJCM-training/resolve/d6b7565ab4d85c0fa752eeb3ac63618c94620edd/MIR-1K/Wavfile/"
# 开发组和留出组的朗读人、歌手都互不重复，每组是 (名字, 前句, 后句, 歌名, 哈希) 喵。
PAIRS = (
    (
        "dev-a",
        "BAC009S0770W0199",
        "BAC009S0770W0210",
        "abjones_1_01",
        "1f1ff5f4690ff83b9370f20fef4b91172913ec68089511d7ff3a5a5aea7c92c2",
    ),
    (
        "dev-b",
        "BAC009S0913W0394",
        "BAC009S0913W0343",
        "Ani_1_01",
        "c765fad88ac03eeec43c90977204bbb92dd45a37197a41b49964d31433346ddd",
    ),
    (
        "hold-c",
        "BAC009S0906W0378",
        "BAC009S0906W0146",
        "bobon_1_01",
        "ad80ea770238b4e01e17828350cc6230bddcb807aa584038ac773d2591a220eb",
    ),
    (
        "hold-d",
        "BAC009S0907W0446",
        "BAC009S0907W0444",
        "stool_2_05",
        "8c6b46402249b7e45316299bdb5f4670066ecce7ecf63c625f82ad1be17b3b40",
    ),
)


def active(x):
    """按 10 ms 窗口算能量，返回逐样本的活跃掩码；阈值取绝对 0.0005 和峰值 8% 的较大者喵。"""
    h = RATE // 100
    z = x[: len(x) // h * h].reshape(-1, h)
    en = np.sqrt(np.mean(z * z, axis=1))
    return np.repeat(en > max(0.0005, 0.08 * en.max()), h)


def _read(path):
    """读一条 16 kHz 单声道 WAV，采样率不对直接报错喵。"""
    x, r = sf.read(path, dtype="float32")
    if r != RATE:
        raise ValueError(f"expected 16 kHz: {path}")
    return x


def _utterance(path):
    """按活跃掩码裁出一句话的首尾，前后各留 30 ms（480 个采样）余量喵。"""
    x = _read(path)
    ix = np.flatnonzero(active(x))
    return x[max(0, ix[0] - 480) : ix[-1] + 481]


def fixtures(root: Path, *, fetch=False, extra_pairs=False, song_controls=False):
    """为每对朗读/歌唱素材造出参考数组并 yield (名字, 参考数组, 起音采样, 活跃下标) 喵。

    右声道是歌手、左声道是伴奏；对白、歌声和背景分别放在 3 条参考轨的第 0/1/2 行喵。
    """
    check_sources(root / "aishell", fetch)
    if extra_pairs:
        check_sources(root / "aishell", fetch, EXTRA_SOURCES)
    rms = lambda x: np.sqrt(np.mean(x * x))
    for case, utterance, preceding, singer, digest in PAIRS + (
        EXTRA_PAIRS if extra_pairs else ()
    ):
        path = root / (singer + ".wav")
        if not path.exists() and fetch:
            with urlopen(MIR + path.name, timeout=30) as res:
                data = res.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"changed recording: {singer}")
            path.write_bytes(data)
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"missing or wrong recording: {path}")
        source = _read(path)
        # q 是前一位朗读者的话，s 是后一位朗读者的话，分别代表提示音和待测词喵。
        q = _utterance(root / "aishell" / (preceding + ".wav"))
        s = _utterance(root / "aishell" / (utterance + ".wav"))
        # MIR-1K 原文件是分轨立体声：左声道伴奏、右声道歌手喵。
        b, v = source.T
        n = min(len(s), len(v), 4 * RATE)
        s, v, b = s[:n], v[:n], b[:n]
        # 只保留朗读和歌唱同时活跃的部分，确保两者真的叠在一起喵。
        ix = np.flatnonzero(active(s) & active(v))
        if len(ix) < RATE * 0.5:
            raise ValueError("insufficient simultaneous source activity")
        # 开发组测 ±3 dB 的对白/歌声响度差再加单源对照；留出组只测基准和短词喵。
        variants = (
            [("both", i) for i in (-3, 0, 3)]
            + [("speech", 0), ("song", 0), ("short", 0)]
            if case.startswith("dev")
            else [("both", 0), ("short", 0)]
        )
        for role, db in variants:
            # 各源增益按同时活跃段的 RMS 归一到 0.055，背景定 0.036，方便横向比较喵。
            target = 0.055
            v0 = v * (target / rms(v[ix]))
            s0 = s * (target / rms(s[ix]) * 10 ** (db / 20))
            b0 = b * (target * 0.72 / rms(b[ix]))
            anchor = q[: 5 * RATE] * target / rms(q[: 5 * RATE])
            if role == "short":
                # short 变体只在激活段中点附近留 ±150 ms 的短词，其余对白清零喵。
                cut = np.zeros(n)
                k = ix[len(ix) // 2]
                cut[max(k - 2400, 0) : min(k + 2400, n)] = 1
                s0 = s0 * cut
            # speech 变体去掉歌声和提示音；song 变体去掉对白和提示音，当反例喵。
            if role == "song":
                s0 *= 0
                anchor *= 0
            if role == "speech":
                v0 *= 0
            # 时间线布局：先放提示音，空半秒，再是对白/歌声/伴奏重叠段，起点在 2.6 秒后喵。
            pre = len(anchor) + RATE // 2
            start = pre + round(2.6 * RATE)
            duration = (n + start + RATE - 1) // RATE + 1
            refs = np.zeros((3, duration * RATE), np.float32)
            refs[0, : len(anchor)] = anchor
            refs[:, start : start + n] = np.stack([s0, v0, b0])
            if role != "speech":
                # 提示音和正式段之间的空隙也铺上歌手的早期片段和伴奏，模拟真实整首歌喵。
                refs[1, pre:start] = source[-(start - pre) :, 1] * (target / rms(v[ix]))
                refs[2, pre:start] = source[-(start - pre) :, 0] * (
                    target * 0.72 / rms(b[ix])
                )
            yield f"{case}-{role}{db}", refs, start, ix
            if song_controls and role == "both" and db == 0:
                # 对照：前一位朗读者还在，但歌声响起后没有任何对白，不该凭空拆出说话人喵。
                control = refs.copy()
                control[0, start:] = 0
                yield f"{case}-song-after-dialogue", control, start, ix


def score(project: Path, refs: np.ndarray, start: int, indices: np.ndarray):
    """把工程里的语音/歌声/背景三条总线叠起来，对参考轨做最小二乘求串扰增益和信噪比喵。"""
    tl = json.loads((project / "timeline.json").read_text())
    ix = start + indices
    ref = refs[:, ix].T
    buses = {k: np.zeros(len(ix)) for k in ("speech", "music_vocals", "background")}
    for t in tl["tracks"]:
        if t["kind"] in buses:
            buses[t["kind"]] += _read(project / t["file"])[ix]
    rendered = np.stack(list(buses.values()), axis=1)
    # 求 3 条总线的渲染矩阵到 3 条参考轨的线性映射；对角线是希望接近 1 的“正确归属”喵。
    gains = np.linalg.lstsq(ref, rendered, rcond=None)[0]

    def snr(i):
        """算第 i 条参考轨相对重建误差的信噪比（dB），没声音就返回 None 喵。"""
        z = ref[:, i]
        delta = z - rendered[:, i]
        return (
            round(
                float(10 * np.log10(max(1e-12, z @ z) / max(1e-12, delta @ delta))), 2
            )
            if np.any(z)
            else None
        )

    return {
        "speech_tracks": sum(t["kind"] == "speech" for t in tl["tracks"]),
        "spoken_to_speech": float(gains[0, 0]),
        "sung_to_speech": float(gains[1, 0]),
        "spoken_to_song": float(gains[0, 1]),
        "sung_to_song": float(gains[1, 1]),
        "spoken_snr_db": snr(0),
        "sung_snr_db": snr(1),
    }


def main():
    """跑完所有对白配乐场景，逐个案写成工程并汇总串扰/信噪比分数喵。"""
    from bvr import Decomposer, DecompositionConfig

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--song-controls",
        action="store_true",
        help="keep the preceding reader but omit all dialogue over the song",
    )
    p.add_argument(
        "--extra-pairs",
        action="store_true",
        help="also score two additional disjoint readers and singers",
    )
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error("use a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    e = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=3),
        models_dir=args.models_dir,
    )
    rows = {}
    for name, refs, start, ix in fixtures(
        args.sources,
        fetch=args.fetch,
        extra_pairs=args.extra_pairs,
        song_controls=args.song_controls,
    ):
        dest = args.output / name
        e.decompose((refs.sum(0), RATE), dest)
        rows[name] = score(dest, refs, start, ix)
    (args.output / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
