"""自适应说话人日志内部用的小型数据结构喵。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _ChunkSlot:
    """某个 chunk 里单个局部说话人 slot 的活动区间与 solo 统计，不可变喵。"""

    chunk: int  # 所属滑窗 chunk 的序号
    slot: int  # chunk 内的局部 speaker slot 编号
    spans: tuple[tuple[int, int], ...]  # 全部活跃区间，单位是采样点
    active_samples: int  # 活跃区间的总采样点数
    solo_spans: tuple[tuple[int, int], ...] = ()  # 仅该 slot 单独活跃的区间
    solo_samples: int = 0  # solo 区间总采样点数；为 0 说明全是 overlap
    overlap_only: bool = False  # 是否完全没有 solo 证据


@dataclass(frozen=True)
class _EmbeddedSlot:
    """slot 与其说话人嵌入向量的配对。"""

    slot: _ChunkSlot
    embedding: np.ndarray


def _round_half_up(value: float) -> int:
    """四舍五入到整数，返回 int；负数场景本喵用不到，别乱喂。"""
    return int(np.floor(value + 0.5))
