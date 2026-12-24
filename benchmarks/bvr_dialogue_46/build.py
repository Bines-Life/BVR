"""从固定版本测试 shard 构建 46 段确定性单声道混音和对齐的说话人参考喵。"""

import argparse
import hashlib
import io
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import lfilter

# 采样率与随机种子固定下来，保证每次重建的 46 段混音逐字节可复现喵。
RATE = 16000
SEED = 46112510
# 源数据都钉死在 HuggingFace 上的具体提交，别偷偷换成最新版。
LIBRI = "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/"
AISHELL = "https://huggingface.co/datasets/TwinkStart/AISHELL-1/resolve/2a509ef3a7a88d3234205eaeecba39fdd9d50518/"
# 英语取 LibriSpeech clean/test，中文取 AISHELL-1 的 test 分片 0 和 2 喵。
SHARDS = {
    "en": LIBRI + "clean/test/0000.parquet",
    **{f"zh{i}": AISHELL + f"data/test-0000{i}-of-00003.parquet" for i in (0, 2)},
}


def pool(cache, lang):
    """下载并整理某一语种的候选语句，返回一个按需挑人的 `choose(n)` 闭包喵。

    每个说话人的语句会被打乱，`choose` 优先挑使用次数最少的不同说话人，
    并裁掉句首句尾的静音，同时记录来源、文本和裁剪区间。
    """
    rng = random.Random(SEED + int(lang == "zh"))
    speakers = defaultdict(list)
    for key, url in SHARDS.items():
        if not key.startswith(lang):
            continue
        path = cache / f"{key}.parquet"
        # 先下载到 `.download` 临时名，完整落盘后再替换，半截文件不会污染缓存。
        if not path.exists():
            part = path.with_suffix(".download")
            urllib.request.urlretrieve(url, part)
            part.replace(path)
        table = pq.read_table(path)
        for row in table.to_pylist():
            name = row["id"] if lang == "en" else row["name"]
            speaker = (
                str(row["speaker_id"])
                if lang == "en"
                else row["WavPath"].split("/")[-2]
            )
            raw = row["audio"]["bytes"]
            with sf.SoundFile(io.BytesIO(raw)) as audio:
                duration = len(audio) / audio.samplerate
                # 只收 16 kHz 单声道、时长 2.25～6.5 秒的句子，太短太长都不要。
                if (
                    audio.channels != 1
                    or audio.samplerate != RATE
                    or not 2.25 <= duration <= 6.5
                ):
                    continue
            speakers[speaker].append((name, row["text"], key, raw))
    order = sorted(speakers)
    for sp in order:
        rng.shuffle(speakers[sp])
    rng.shuffle(order)
    usage = Counter()

    def choose(n):
        """挑出 `n` 位不同说话人并各取一句，返回 `[(波形, 元数据)]` 列表喵。"""
        candidates = [sp for sp in order if speakers[sp]]
        # 先随机打乱候选顺序，再按已使用次数升序取人，避免总抓住同几位说话人。
        rng.shuffle(candidates)
        selected = sorted(candidates, key=usage.__getitem__)[:n]
        if len(selected) != n:
            raise ValueError("too few distinct speakers")
        utterances = []
        for sp in selected:
            usage[sp] += 1
            name, text, key, raw = speakers[sp].pop()
            x, _ = sf.read(io.BytesIO(raw), dtype="float32")
            # 保留整句内容，只用宽裕的边界裁掉首尾静音喵。
            active = np.flatnonzero(np.abs(x) > np.max(np.abs(x)) * 0.015)
            # 前后各留 2401 个采样（约 150 ms）安全边距，避免切到气口。
            lo, hi = max(0, active[0] - 2400), min(len(x), active[-1] + 2401)
            x = x[lo:hi]
            meta = {
                "speaker": sp,
                "utterance": name,
                "text": text,
                "shard": key,
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                "trim_samples": [int(lo), int(hi)],
            }
            utterances.append((x, meta))
        return utterances

    return choose


def rms(x):
    """用 float64 算整段信号的 RMS，返回 Python float 喵。"""
    return float(np.sqrt(np.mean(np.square(x, dtype="float64"))))


def bed(kind, n, rng):
    """生成长度 `n` 的背景噪声：`noise` 是有色噪声，`instrumental` 是合成琶音，其余为静音喵。"""
    if kind == "noise":
        # 一阶低通噪声叠加少量白噪声，听感更像真实底噪。
        return lfilter([1], [1, -0.92], rng.normal(size=n)) + 0.2 * rng.normal(size=n)
    if kind == "instrumental":
        # 按 0.42 秒一拍循环八个音高的和弦，包络前快后慢，模拟合成配乐。
        t = np.arange(n) / RATE
        beat = 0.42
        chord = np.array(
            [130.813, 164.814, 195.998, 246.942, 146.832, 174.614, 220.0, 261.626]
        )
        note = chord[(t / beat).astype(int) % len(chord)]
        phase = 2 * np.pi * np.cumsum(note) / RATE
        within = np.mod(t, beat)
        env = (1 - np.exp(-within * 80)) * np.exp(-within * 6)
        return env * (
            np.sin(phase) + 0.33 * np.sin(2 * phase) + 0.16 * np.sin(3 * phase)
        )
    return np.zeros(n)


def write_case(root, idx, k, j, choose, lang):
    """写出单个人数 `k` 的案例：各轨参考、混音、背景和 manifest 条目，返回该案例的元数据喵。"""
    name = f"BVR-{idx + 1:03d}"
    folder = root / "cases" / name
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + idx)
    # 背景类型在 clean/noise/echo/instrumental 之间按索引轮换。
    kind = ("clean", "noise", "echo", "instrumental")[(j // 2 + j % 2 + k) % 4]
    timing = (
        "solo"
        if k == 1
        else ("turns", "staggered", "simultaneous", "quiet_overlap", "staggered")[j % 5]
    )
    # 在不同人数组之间轮换背景与发言时序的搭配，防止某种组合被固定绑定喵。
    sources = choose(k)
    if timing == "quiet_overlap":
        # 让最长的句子排在最后，压低增益时听起来才像弱声插话。
        sources.sort(key=lambda it: -len(it[0]))
    tracks, starts, metadata = [], [], []
    for i, (x, meta) in enumerate(sources):
        # 第一人（或同时起声）从前导静音后开始；轮流则等上一句完全结束再开口。
        if i == 0 or timing == "simultaneous":
            start = RATE // 8
        elif timing == "turns":
            start = starts[-1] + len(tracks[-1]) + RATE // 5
        else:
            # 错开重叠：每人的起点落在上一句的 36% 或 29% 时长处。
            start = starts[-1] + round(
                len(tracks[-1]) * (0.36 if timing == "staggered" else 0.29)
            )
        # quiet_overlap 时最后一位说话人降 10 dB；其余按序号每人递减 1.5 dB。
        db = -10.0 if i == k - 1 and timing == "quiet_overlap" else -1.5 * i
        # 先统一到 0.06 RMS，再施加相对增益（dB 转线性）。
        x = x.astype("float64") * (0.06 / rms(x)) * 10 ** (db / 20)
        if kind == "echo":
            # 回声背景给每轨叠加两次延迟副本，延迟量随说话人序号递增。
            delay = round(RATE * (0.075 + 0.013 * i))
            dry = x
            x = np.pad(dry, (0, 2 * delay))
            x[delay : delay + len(dry)] += 0.36 * dry
            x[2 * delay :] += 0.17 * dry
        starts.append(start)
        tracks.append(x)
        metadata.append(
            {
                **meta,
                "start_sample": start,
                "relative_db": db,
                "reference": f"ref-{i + 1}.wav",
            }
        )
    # 混音总长取所有轨结束位置的最大值，再多留 0.2 秒尾巴。
    length = max(s + len(x) for s, x in zip(starts, tracks)) + RATE // 5
    refs = np.zeros((k, length))
    for i, (start, x) in enumerate(zip(starts, tracks)):
        refs[i, start : start + len(x)] = x
    speech = refs.sum(axis=0)
    bg = bed(kind, length, rng)
    # 噪声/配乐在 4 dB 与 10 dB 两档 SNR 间轮换；clean 和 echo 不加背景增益。
    snr = (4, 10)[(j // 4) % 2] if kind in ("noise", "instrumental") else None
    if snr is not None:
        bg *= rms(speech) * 10 ** (-snr / 20) / rms(bg)
    mix = speech + bg
    # 统一峰值缩放，确保混音、背景和每条参考都在 ±0.9 以内不削波。
    scale = min(1.0, 0.9 / max(abs(mix).max(), abs(refs).max(), abs(bg).max()))
    for path, signal in [
        ("mix.wav", mix),
        ("background.wav", bg),
        *[(m["reference"], r) for m, r in zip(metadata, refs)],
    ]:
        sf.write(
            folder / path, (scale * signal).astype("float32"), RATE, subtype="FLOAT"
        )
    return {
        "id": name,
        "language": lang,
        "count": k,
        "timing": timing,
        "background": kind,
        "snr_db": snr,
        "duration_s": length / RATE,
        "mixture_pcm_sha256": hashlib.sha256(
            (scale * mix).astype("<f4").tobytes()
        ).hexdigest(),
        "speakers": metadata,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if (args.output / "cases").exists():
        parser.error("choose a new output directory to avoid replacing cases")
    choose = {lang: pool(args.cache, lang) for lang in ("en", "zh")}
    cases = []
    # 人数配比固定为 11 段单人、25 段双人、10 段三人，中英文交替出现喵。
    for k, number in ((1, 11), (2, 25), (3, 10)):
        for j in range(number):
            lang = ("zh", "en")[len(cases) % 2]
            cases.append(write_case(args.output, len(cases), k, j, choose[lang], lang))
    data = {"seed": SEED, "sample_rate": RATE, "source_shards": SHARDS, "cases": cases}
    (args.output / "manifest.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + chr(10)
    )
    print(len(cases), "cases,", sum(c["count"] for c in cases), "reference tracks")
