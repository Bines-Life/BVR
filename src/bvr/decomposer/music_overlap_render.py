"""把验证过的局部语音与音乐 image 拼回原 mixture，同时保持总和不变喵。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .music_overlap_evidence import MUSIC_PAIR_ORIGIN, MusicPair
from .music_overlap_tracks import spliced_clips
from .types import _SpeechCandidate


class MusicEdits:
    """维护可变的 tracks、residual 和 bed，并按块把新 image 写进去喵。"""

    def __init__(
        self,
        tracks: list[_SpeechCandidate],
        residual: np.ndarray,
        bed: np.ndarray,
        rate: int,
    ):
        """记录初始 tracks、残差、bed 和采样率，并清空边界缓存喵。"""
        self.tracks = list(tracks)
        self.residual = residual
        self.bed = bed
        self.rate = rate
        # anchors 存每个 track 最近一次写入的 embedding，供 assign_pair 做身份匹配。
        self.anchors: dict[int, np.ndarray] = {}
        # _owned 标记哪些 track 的 audio 已经拷贝成独立数组，可以安全改写。
        self._owned: set[int] = set()
        # _edge 缓存上一次写入时块尾两侧的原始样本，供相邻块平滑衔接。
        self._edge: dict[int, np.ndarray] = {}
        # _end 是上一个被接受块的结束采样点，用来判断两块是否紧挨着。
        self._end = -1

    def apply(
        self, pair: MusicPair, order: tuple[int, int], lo: int, hi: int, start: int
    ) -> None:
        """把这一块的语音和伴奏写进 tracks、bed 和 residual 喵。

        order 是 pair 里两个 speaker 分别对应的 track 下标；lo..hi 是替换范围，
        start 是块上下文起点，所有下标都相对整段音频。
        """
        # 第一次写入前先把 residual 和 bed 拷贝一份，别改到调用方的原始数组。
        if not self._owned:
            self.residual = self.residual.copy()
            self.bed = self.bed.copy()
        # 边界淡入淡出最多 20 ms，同时不超过块长的一半喵。
        fade = min(round(0.020 * self.rate), (hi - lo) // 2)
        sources = {idx: c.audio for idx, c in zip(order, pair.speakers, strict=True)}
        # 用 -1 代表 bed，和 track 下标区分开。
        sources[-1] = pair.accompaniment
        # 相邻的已接受块之间，要把估计值跨边界混合，而且说话人顺序要保持一致。
        # 这时候淡回旧的混合 guide 会让每个窗边缘都重新冒出一点串音喵。
        join = (
            fade > 0
            and self._end == lo
            and lo - start >= fade
            and self._edge.keys() == sources.keys()
            and all(len(a) == 2 * fade for a in self._edge.values())
        )
        first = lo - fade if join else lo
        weight = np.ones(hi - first, dtype=np.float32)
        # 升余弦形状的淡入曲线，平方之后过渡更平滑。
        ramp = np.sin(np.linspace(0, np.pi / 2, fade, dtype=np.float32)) ** 2
        # 左边不是音频开头、又不是接续块时才淡入；右边同理淡出。
        if first > 0 and fade and not join:
            weight[:fade] = ramp
        if hi < len(self.bed) and fade:
            weight[-fade:] = ramp[::-1]
        for idx, c in zip(order, pair.speakers, strict=True):
            # 新说话人，也就是下标等于当前 track 数时，追加一条空 audio 的 track 占位喵。
            if idx == len(self.tracks):
                self.tracks.append(
                    replace(c, audio=np.zeros_like(self.bed), clips=(), cluster_id=None)
                )
            elif idx not in self._owned:
                self.tracks[idx] = replace(
                    self.tracks[idx], audio=self.tracks[idx].audio.copy()
                )
            self._owned.add(idx)
            old = self.tracks[idx]
            # clips 只保留块外未被替换的部分，再叠上新的 clips。
            clips = spliced_clips(
                old.clips,
                c.clips,
                lo / self.rate,
                hi / self.rate,
                start / self.rate,
                fade / self.rate if lo > 0 else 0.0,
                fade / self.rate if hi < len(self.bed) else 0.0,
            )
            self.tracks[idx] = replace(
                old,
                clips=clips,
                origins=tuple(
                    dict.fromkeys(
                        (*old.origins, "spleeter:music_first_vocals", MUSIC_PAIR_ORIGIN)
                    )
                ),
                # 身份信息以已有的为准，没有才用新 candidate 的。
                speaker_id=old.speaker_id or c.speaker_id,
                display_name=old.display_name or c.display_name,
                identity_score=c.identity_score if c.speaker_id else old.identity_score,
            )
            self.anchors[idx] = c.embedding
        # 接续块用 2*fade 的混合曲线，把上一块尾部缓存的值平滑过渡到新值喵。
        blend = (
            np.sin(np.linspace(0, np.pi / 2, 2 * fade, dtype=np.float32)) ** 2
            if join
            else None
        )
        for idx, source in sources.items():
            values = source[first - start : hi - start]
            if blend is not None:
                values = values.copy()
                values[: 2 * fade] = (
                    self._edge[idx] * (1 - blend) + values[: 2 * fade] * blend
                )
            dest = (self.bed if idx == -1 else self.tracks[idx].audio)[first:hi]
            delta = weight * (values - dest)
            dest += delta
            # speech 从 bed 搬走多少，residual 就要相应扣掉多少，保证总和守恒。
            if idx != -1:
                self.residual[first:hi] -= delta
        # 缓存块尾前后各 fade 个样本，供下一个紧邻块做接续混合；越界就清空喵。
        edge = hi - start
        self._edge = (
            {idx: src[edge - fade : edge + fade].copy() for idx, src in sources.items()}
            if fade and edge + fade <= len(pair.accompaniment)
            else {}
        )
        self._end = hi
