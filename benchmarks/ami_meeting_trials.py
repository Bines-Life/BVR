"""导出真实 AMI 头戴麦克风混音，标注和人数都不交给 BVR，只让引擎自己盲分喵。"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.models import file_sha256

# 推理前人工挑好的 8 秒片段起点，顺序固定为：单人、轮流、重叠、三人喵。
STARTS = {
    "EN2002b": (48.5, 615, 886.5, 1399.5),
    "TS3003a": (66, 1361, 831, 1041),
    "ES2004c": (101.5, 609.5, 1451.5, 531.5),
}
ADDITIONAL = {
    "ES2004b": (67, 2134.5, 513.5, 1813),
    "TS3003b": (61, 1733, 2037.5, 1461.5),
    "IS1009a": (67.5, 601.5, 582.5, 325.5),
}
UNSEEN = {
    "ES2011c": (75, 821, 767.5, 1253),
    "IB4010": (60, 139, 1881, 1135.5),
    "TS3004d": (65, 953, 2423.5, 1298.5),
}
GROUPS = {"original": STARTS, "additional": ADDITIONAL, "unseen": UNSEEN}
VALIDATION_SHA256 = "28c1344d598c6dde0dc9ffc95b740f21c28a8aea1fe975357b2ffdb44d449ae1"
SHARD_SHA256 = "d0d57a08d591f0eb22a039e9c7da87715735b6fe13ff87f79268a5d9bd960b1a"


def excerpts(shard: Path, *, group: str = "original"):
    """从指定 AMI shard 按 `GROUPS` 里的起点切片，产出 `(名称, 混音, 帧级标签, 说话人 ID)`。

    shard 的 SHA256 必须和预期的固定值一致；每个会议按 solo/turns/duet/three 四种片段各切一段，
    标签以 50 帧/秒对齐到 400 帧（8 秒），只保留确实开口过的说话人喵。
    """
    import pyarrow.parquet as pq

    starts = GROUPS[group]
    # unseen 组用 validation shard，其余组共用同一个测试 shard，指纹不符就直接拒绝加载。
    expected = VALIDATION_SHA256 if group == "unseen" else SHARD_SHA256
    if file_sha256(shard) != expected:
        raise ValueError(f"unexpected AMI IHM shard for {group}")
    seen = set()
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        meeting = row["audio"]["path"].split(".")[0]
        if meeting not in starts or meeting in seen:
            continue
        audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if rate != 16000 or audio.ndim != 1:
            raise ValueError("expected a 16 kHz mono headset mix")
        ids = sorted(set(row["speakers"]))
        events = list(
            zip(
                row["timestamps_start"],
                row["timestamps_end"],
                row["speakers"],
                strict=True,
            )
        )
        for kind, start in zip(
            ("single", "turns", "duet", "three"), starts[meeting], strict=True
        ):
            # 以 320 采样（20 ms）为一帧，8 秒共 400 帧；把片段时间映射到帧下标再贴标签。
            lo = round(start * 50)
            labels = np.zeros((len(ids), 400), dtype=bool)
            for s, e, who in events:
                a, b = max(0, round(s * 50) - lo), min(400, round(e * 50) - lo)
                if a < b:
                    labels[ids.index(who), a:b] = True
            # 丢掉这 8 秒里从没出声的说话人，别让空标签混进评测喵。
            keep = labels.any(axis=1)
            yield (
                f"{meeting}-{kind}",
                audio[lo * 320 : (lo + 400) * 320],
                labels[keep],
                [i for i, k in zip(ids, keep, strict=True) if k],
            )
        seen.add(meeting)
        if seen == starts.keys():
            return
    raise ValueError(f"missing meetings: {starts.keys() - seen}")


def activity_metrics(mix, estimates, labels):
    """对一段片段做一次最优匹配，同时统计静音、重复和漏掉的输出轨喵。

    返回包含期望人数、实际输出数、每个参考人的 solo precision/recall/F1 以及重叠帧计数一致率的字典。
    """
    n = labels.shape[1]

    def power(x):
        """按 320 采样一帧计算每帧平均功率，输入先拉平成整帧再求均值。"""
        frames = np.asarray(x, dtype=float).reshape(-1, n, 320)
        return np.mean(frames**2, axis=-1)

    orig = power(mix)[0]
    wave = power(estimates)
    # 静音门限同时受绝对下限 -55 dB 和原混音能量的 2.5% 约束，避免极弱底噪被当成说话。
    floor = np.maximum(10 ** (-55 / 10), 0.025 * orig)
    on = wave > np.maximum(floor, 10 ** (-35 / 10) * wave.max(axis=1, keepdims=True))
    # 单人锚点处要求所配轨确实有声，并且比其余任何竞争轨都高出至少 6 dB 喵。
    others = (
        np.stack(
            [
                np.maximum.reduce(np.delete(wave, j, axis=0), axis=0, initial=0)
                for j in range(len(wave))
            ]
        )
        if len(wave)
        else wave
    )
    dominant = on & (wave > 4 * others)
    counts = labels.sum(0)
    target = labels & (counts == 1)
    pred = dominant & (counts <= 1)
    tp = target.astype(float) @ pred.T
    precision = tp / np.maximum(1, pred.sum(1))
    recall = tp / np.maximum(1, target.sum(1)[:, None])
    f1 = 2 * tp / np.maximum(1, target.sum(1)[:, None] + pred.sum(1))
    i, j = linear_sum_assignment(-f1)
    # 先用全 0 占位，匹配不到的参考人保留 0 分而不是被悄悄忽略。
    matches = [
        {"track": None, "solo_precision": 0.0, "solo_recall": 0.0, "solo_f1": 0.0}
        for _ in labels
    ]
    for k, t in zip(i, j, strict=True):
        matches[k] = {
            "track": int(t),
            "solo_precision": float(precision[k, t]),
            "solo_recall": float(recall[k, t]),
            "solo_f1": float(f1[k, t]),
        }
    # 重叠帧上比较“有声输出轨条数”与“实际说话人数”是否相等，没有重叠帧时记 None。
    ov = counts >= 2
    return {
        "expected": len(labels),
        "count": len(wave),
        "people": matches,
        "solo_macro_f1": float(np.mean([m["solo_f1"] for m in matches])),
        "overlap_count_agreement": float(np.mean(on.sum(0)[ov] == counts[ov]))
        if ov.any()
        else None,
    }


def main():
    """解析命令行参数、逐片段跑 BVR 分解并写出 `report.json`。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--group", choices=tuple(GROUPS), default="original")
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--refine-crowded-speech", action="store_true")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    engine = Decomposer(
        DecompositionConfig(
            auto_download=False,
            num_threads=args.threads,
            refine_crowded_speech=args.refine_crowded_speech,
        ),
        models_dir=args.models_dir,
    )
    results = {}
    # 每个片段单独建子目录，导出后只把 `SPEECH` 类轨拿去和帧标签比对喵。
    for name, mix, labels, people in excerpts(args.shard, group=args.group):
        dest = args.output / name
        proj = engine.decompose((mix, 16000), dest)
        tracks = [t for t in proj.tracks if t.kind is TrackKind.SPEECH]
        waves = [sf.read(dest / t.file, dtype="float32")[0] for t in tracks]
        results[name] = {
            **activity_metrics(mix, waves, labels),
            "reference_ids": people,
            "tracks": [t.track_id for t in tracks],
            "route": proj.metadata["separation_route"],
        }
    (args.output / "report.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
