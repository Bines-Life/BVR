"""固定读者的压力测试：在录音自然返回的那一刻把整段音频截断喵。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from librimix_prefix import cases as recipes
from scored_dialogue import score_mixtures


def first_return(refs, rate=16000):
    """只用干净的参考轨能量找第一个“停顿后重新开口”的位置，不依赖任何模型喵。"""
    # 按 20 ms 一帧切分，帧宽 320 个采样，尾部不足一帧的丢掉。
    width = round(0.02 * rate)
    n = len(refs[0]) // width
    data = np.stack(refs)[:, : n * width].reshape(len(refs), n, width)
    power = (data * data).mean(axis=2)
    # 门限取 -55 dBFS 与各轨自身最大值 -30 dB 的较大者，只算真有声音的帧喵。
    on = power > np.maximum(10 ** (-55 / 10), power.max(axis=1, keepdims=True) * 0.001)
    # 定位条件：至少 360 ms 安静后出现 100 ms 有声；返回者之前说过话，且此刻还有别人在响喵。
    for j in range(120, min(n - 4, 400)):
        for i, row in enumerate(on):
            if (
                row[: j - 18].sum() >= 40
                and not row[j - 18 : j].any()
                and row[j : j + 5].all()
                and (on[:, j : j + 5].sum(axis=0) >= 2).sum() >= 3
            ):
                return (j + 5) * width
    return None


def cases(sources, fetch=False, *, batch="26-35", exclude=(3, 19)):
    """遍历指定 batch 的 LibriMix 配方，挑出有“自然返回”的片段并按弃用读者过滤喵。"""
    # 选切点之前先排除诊断用的那条配方里出现的所有读者喵。
    scenes = list(recipes(sources, fetch, batch=batch))
    rows = {}
    for count in (2, 3):
        with (sources / f"libri{count}mix_test-clean.csv").open(newline="") as f:
            rows[count] = list(csv.DictReader(f))
    count, row = exclude
    # 从 CSV 里取出被排除配方的读者 id 集合，后续有交集的场景直接跳过喵。
    excluded = {s.split("-")[0] for s in rows[count][row - 1]["mixture_ID"].split("_")}
    for name, mix, refs in scenes:
        count = len(refs)
        if count == 1:
            continue
        num = int(name.split("-")[1])
        readers = {
            s.split("-")[0] for s in rows[count][num - 1]["mixture_ID"].split("_")
        }
        if excluded & readers:
            continue
        end = first_return(refs)
        # 有返回点就把混音和参考轨统一截断到返回点，输出用例喵。
        if end:
            yield name, mix[:end], [s[:end] for s in refs]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--batch", choices=("26-35", "36-45"), default="26-35")
    p.add_argument(
        "--exclude",
        choices=("3mix-19", "2mix-27"),
        default="3mix-19",
        help="exclude all readers from this diagnosis recipe",
    )
    args = p.parse_args()
    count, number = map(int, args.exclude.split("mix-"))
    score_mixtures(
        cases(args.sources, args.fetch, batch=args.batch, exclude=(count, number)),
        args.output,
        args.models_dir,
    )
