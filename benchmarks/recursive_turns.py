"""检查同一批朗读者换句子、换音量和换顺序时，身份归属是否还能保持连续喵。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from echo_scenes import align, delay
from scored_dialogue import score_mixtures
from stereo_dialogue import RATE, voice
from stereo_sources import ACTIVITY_HOLDOUT, fetch_files

# 三位朗读者各取 3 条连续语料（prefix 加序号就是文件名），音量略有差别喵。
READERS = (
    ("7176-92135-", 9),
    ("8455-210777-", 23),
    ("6829-68769-", 2),
)


def cases(root, fetch=False):
    """读取三人的 4 秒素材，拼出重复、换句、中间加入和双句重复等连续性场景喵。"""
    extra = json.loads(
        Path(__file__).with_name("recursive_utterances.json").read_text()
    )
    files = {k + ".flac": v for k, v in extra.items()}
    for prefix, first in READERS:
        name = f"{prefix}{first:04}.flac"
        files[name] = ACTIVITY_HOLDOUT[name]
    if fetch:
        fetch_files(root, files)
    for name, (_, digest) in files.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid source: {name}")
    people = [
        [
            voice(root, f"{prefix}{first + i:04}.flac", 0, level)[: 4 * RATE]
            for i in range(3)
        ]
        for (prefix, first), level in zip(READERS, (0.060, 0.048, 0.052), strict=True)
    ]
    # blocks[i][k] 是第 i 句、第 k 个人；offsets 让每个人的错开时间各不相同喵。
    offsets = [(0, 0.36, 0.72), (0.53, 0, 0.27), (0.31, 0.67, 0)]
    blocks = [
        align([delay(people[k][i], times[k]) for k in range(3)])
        for i, times in enumerate(offsets)
    ]
    # programs[k] 把第 k 个人的三句首尾接起来，代表“同一个人换了内容”喵。
    programs = [np.concatenate([block[k] for block in blocks]) for k in range(3)]
    # brief 只在中间那一段插入第 3 个人，其余两段静音喵。
    brief = np.concatenate(
        [np.zeros_like(blocks[0][2]), blocks[1][2], np.zeros_like(blocks[2][2])]
    )
    # 同一位读者的不同句子可以彼此重叠，但仍然只属于同一个人喵。
    retake = np.concatenate([blocks[1][0], blocks[2][0], blocks[0][0]])
    for name, refs in [
        ("three-repeat", [np.tile(z, 3) for z in blocks[0]]),
        ("three-change-sentences", programs),
        ("third-joins-middle", [*programs[:2], brief]),
        ("two-change-sentences", programs[:2]),
        ("two-plus-double-take", [programs[0] + 0.55 * retake, programs[1]]),
    ]:
        yield name, sum(refs), refs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    score_mixtures(cases(a.sources, a.fetch), a.output, a.models_dir)
