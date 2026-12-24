"""在导出之后才拼参考音频，素材取自 AMI 的个体头戴麦克风朗读喵。"""

import io
from pathlib import Path

import numpy as np
import soundfile as sf

from bvr.models import file_sha256

# 固定到 edinburghcstr/ami 的指定提交，只读 ihm/test-*.parquet 这四个 shard 喵。
SHARDS = (
    "d95920dccc6924c15215239461bf5d1152fe07c9c61add073bd12da26dd602e0",
    "07a2b1c407cf36bc1e66c1362b0248ed32c897edc2a116549d1dc6b456dc2325",
    "83cde21e55fc884295585327b0ee334cba47ad53bdb787dd5f97437067aca5f8",
    "3312bb79400ddef62d5a0097e124dfabe86a693b4643e7fef7d72a62588280d7",
)
RATE = 16000


def read_microphones(shards: list[Path], cases: dict):
    """从四个固定 IHM shard 里按时间窗裁出每位说话人的单声道参考，返回 `{用例: {说话人: (波形, 有效掩码)}}`。

    每个 shard 的 SHA256 都必须命中 `SHARDS` 且不能重复；片段之外的采样保持为 0，掩码标出有效区域喵。
    """
    import pyarrow.parquet as pq

    remaining = set(SHARDS)
    results = {name: {} for name in cases}
    meta = ["meeting_id", "begin_time", "end_time", "speaker_id"]
    for path in shards:
        digest = file_sha256(path)
        if digest not in remaining:
            raise ValueError(f"unexpected or duplicate IHM shard: {path}")
        remaining.remove(digest)
        reader = pq.ParquetFile(path)
        for group in range(reader.num_row_groups):
            rows = reader.read_row_group(group, columns=meta).to_pylist()
            audio = None
            for i, r in enumerate(rows):
                for name, (meeting, start, length) in cases.items():
                    # 只保留和当前窗有交集的朗读行；音频列懒加载，第一次命中才读整组。
                    if (
                        r["meeting_id"] != meeting
                        or r["begin_time"] >= start + length / RATE
                        or r["end_time"] <= start
                    ):
                        continue
                    if audio is None:
                        audio = reader.read_row_group(group, columns=["audio"])["audio"]
                    wave, rate = sf.read(
                        io.BytesIO(audio[i].as_py()["bytes"]), dtype="float32"
                    )
                    if rate != RATE or wave.ndim != 1:
                        raise ValueError(f"unexpected headset format in {path}")
                    who = r["speaker_id"]
                    mapping = results[name]
                    if who not in mapping:
                        mapping[who] = (
                            np.zeros(length, "float32"),
                            np.zeros(length, bool),
                        )
                    target, valid = mapping[who]
                    # 把朗读在窗内的部分贴到相对偏移处，窗外的采样直接裁掉喵。
                    a = round(r["begin_time"] * RATE) - round(start * RATE)
                    lo = max(0, a)
                    hi = min(length, a + len(wave))
                    if hi > lo:
                        target[lo:hi] = wave[lo - a : hi - a]
                        valid[lo:hi] = True
    if remaining:
        raise ValueError("provide all four pinned IHM test shards")
    return results
