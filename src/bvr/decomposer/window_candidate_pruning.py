"""对窗口化说话人 track 做证据裁剪，并生成干净的 gating 锚点喵。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..embedding import l2_normalize
from ..errors import BvrError
from .constants import (
    _WINDOWED_DUPLICATE_WAVEFORM_SIMILARITY,
    _WINDOWED_GATING_MIN_ANCHOR_SECONDS,
    _WINDOWED_MAX_REDUNDANT_EXCLUSIVE_ENERGY,
    _WINDOWED_MERGE_MIN_ADVANTAGE_SECONDS,
    _WINDOWED_MIXED_RESIDUAL_WAVEFORM_SIMILARITY,
    _WINDOWED_RESIDUAL_GAIN_THRESHOLD,
    _WINDOWED_SAME_SPEAKER_MERGE_SIMILARITY,
    _WINDOWED_WEAK_CLUSTER_SILHOUETTE,
)
from .context import _DecomposerContext
from .types import _SpeechCandidate
from .window_candidate_evidence import (
    _active_waveform_correlation,
    _clip_overlap_seconds,
    _dominance_intervals,
    _exclusive_energy_ratios,
    _frame_energies,
    _merge_complementary_same_speaker,
    _residual_gain,
    _window_candidate_quality,
)


class WindowCandidatePruningMixin(_DecomposerContext):
    """裁剪重复的窗口化 cluster，并构建干净的 gating 锚点。"""

    def _prune_windowed_candidates(
        self,
        candidates: Sequence[_SpeechCandidate],
        *,
        mixture: np.ndarray | None = None,
    ) -> tuple[list[_SpeechCandidate], dict[str, int]]:
        """拼接之后清掉重复或混进残差的 cluster，返回保留列表和各类计数。

        计数键为 ``duplicate_dropped``、``duplicate_merged``、``redundant_dropped`` 喵。
        """
        candidate_list = list(candidates)
        # 只有 0～1 条时没东西可裁，直接给全零计数返回
        if len(candidate_list) <= 1:
            return candidate_list, {
                "duplicate_dropped": 0,
                "duplicate_merged": 0,
                "redundant_dropped": 0,
            }
        # 先算每条候选的独占能量比，后面质量和合并判断都要用；用 id() 做键防止对象不可哈希
        exclusive_ratios = dict(
            zip(
                (id(candidate) for candidate in candidate_list),
                _exclusive_energy_ratios(candidate_list),
                strict=True,
            )
        )
        # 质量高的先进入 kept，后面的低质量候选只能向它靠拢或合并
        ordered_candidates = sorted(
            candidate_list,
            key=lambda candidate: _window_candidate_quality(
                candidate,
                exclusive_ratios[id(candidate)],
            ),
            reverse=True,
        )
        duplicate_dropped = 0
        duplicate_merged = 0
        redundant_dropped = 0
        kept: list[_SpeechCandidate] = []
        for candidate in ordered_candidates:
            exclusive_ratio = exclusive_ratios[id(candidate)]
            duplicate_index: int | None = None
            duplicate_action: str | None = None
            duplicate_kind = "redundant"
            merged_candidate: _SpeechCandidate | None = None
            for index, existing_candidate in enumerate(kept):
                similarity = float(
                    np.dot(
                        l2_normalize(candidate.embedding),
                        l2_normalize(existing_candidate.embedding),
                    )
                )
                waveform_similarity = _active_waveform_correlation(
                    existing_candidate, candidate
                )
                overlap = _clip_overlap_seconds(existing_candidate, candidate)
                # 重叠时长除以较短的那条，得到相对重叠比例
                overlap_ratio = overlap / max(
                    1e-9,
                    min(existing_candidate.duration, candidate.duration),
                )
                # 独占能量比太低说明这条候选大部分能量都落在别人活跃的区域里
                low_exclusive = (
                    exclusive_ratio <= _WINDOWED_MAX_REDUNDANT_EXCLUSIVE_ENERGY
                )
                silhouette = candidate.cluster_silhouette
                gain = _residual_gain(candidate, kept, mixture)
                # cluster 太松散，或对残差几乎没贡献，都算弱证据
                weak_cluster = (
                    silhouette is not None
                    and silhouette < _WINDOWED_WEAK_CLUSTER_SILHOUETTE
                ) or (gain is not None and gain <= _WINDOWED_RESIDUAL_GAIN_THRESHOLD)
                # 分支一：embedding 很像但时间几乎不重叠，当成同一人的重复片段合并
                if (
                    similarity >= self.config.duplicate_similarity
                    and overlap_ratio <= 0.25
                ):
                    duplicate_index = index
                    duplicate_action = "merge"
                    break
                # 分支二：同说话人、独占能量低，且按区域合并后确实多解释了残差才合并
                if (
                    low_exclusive
                    and similarity >= _WINDOWED_SAME_SPEAKER_MERGE_SIMILARITY
                    and waveform_similarity >= _WINDOWED_DUPLICATE_WAVEFORM_SIMILARITY
                ):
                    trial_merged, advantage_seconds = _merge_complementary_same_speaker(
                        existing_candidate,
                        candidate,
                        [
                            item
                            for other_index, item in enumerate(kept)
                            if other_index != index
                        ],
                        mixture,
                        self.sample_rate,
                    )
                    if advantage_seconds >= _WINDOWED_MERGE_MIN_ADVANTAGE_SECONDS:
                        duplicate_index = index
                        duplicate_action = "merge"
                        merged_candidate = trial_merged
                        break
                # 分支三：波形几乎一样且属于冗余/混合残差，直接丢弃
                redundant = (
                    low_exclusive
                    and waveform_similarity >= _WINDOWED_DUPLICATE_WAVEFORM_SIMILARITY
                    and (
                        waveform_similarity
                        >= _WINDOWED_MIXED_RESIDUAL_WAVEFORM_SIMILARITY
                        or similarity >= 0.80
                        or weak_cluster
                    )
                )
                if redundant:
                    duplicate_index = index
                    duplicate_action = "drop"
                    # 相似度和波形都极高时记为 duplicate，否则算 redundant
                    if similarity >= 0.88 and (
                        waveform_similarity
                        >= _WINDOWED_MIXED_RESIDUAL_WAVEFORM_SIMILARITY
                    ):
                        duplicate_kind = "duplicate"
                    break

            # 没有任何 kept 命中的候选直接进入保留列表
            if duplicate_index is None:
                kept.append(candidate)
                continue
            existing_candidate = kept[duplicate_index]
            if duplicate_action == "drop":
                if duplicate_kind == "duplicate":
                    duplicate_dropped += 1
                else:
                    redundant_dropped += 1
                continue
            merged = (
                merged_candidate
                if merged_candidate is not None
                else self._merge_candidates(existing_candidate, candidate)
            )
            # 合并后保留证据的较大值、支持数的累加值
            merged.window_evidence = max(
                existing_candidate.window_evidence or 0.0,
                candidate.window_evidence or 0.0,
            )
            merged.window_support = (existing_candidate.window_support or 0) + (
                candidate.window_support or 0
            )
            # silhouette 缺省时用 -2.0 兜底，比正常的 [-1, 1] 都低
            merged.cluster_silhouette = max(
                existing_candidate.cluster_silhouette
                if existing_candidate.cluster_silhouette is not None
                else -2.0,
                candidate.cluster_silhouette
                if candidate.cluster_silhouette is not None
                else -2.0,
            )
            kept[duplicate_index] = merged
            duplicate_merged += 1

        # 最终按起始时间排序，保持时间线顺序
        kept.sort(key=lambda candidate: candidate.start)
        return kept, {
            "duplicate_dropped": duplicate_dropped,
            "duplicate_merged": duplicate_merged,
            "redundant_dropped": redundant_dropped,
        }

    def _build_window_gating_anchors(
        self,
        candidates: Sequence[_SpeechCandidate],
    ) -> list[tuple[np.ndarray, bool]]:
        """为每条 stem 在它压过对手的区间上重新提 embedding，返回 (向量, 是否局部锚点)。

        只有 0～1 条时直接复用原 embedding；占优时长不足或提 embedding 失败就退回原值喵。
        """
        if len(candidates) <= 1:
            return [
                (l2_normalize(candidate.embedding), False) for candidate in candidates
            ]
        energies, starts, frame_samples = _frame_energies(candidates, self.sample_rate)
        anchors: list[tuple[np.ndarray, bool]] = []
        for index, candidate in enumerate(candidates):
            intervals = _dominance_intervals(
                energies,
                starts,
                frame_samples,
                self.sample_rate,
                index,
            )
            # 累加占优区间总时长，够长才值得单独提 embedding
            duration = sum(end - start for start, end in intervals)
            if duration >= _WINDOWED_GATING_MIN_ANCHOR_SECONDS:
                try:
                    anchor = self._embed_track(candidate.audio, intervals)
                    anchors.append((l2_normalize(anchor), True))
                    continue
                # 提 embedding 失败不致命，下面会退化回整条候选的 embedding
                except (BvrError, OSError, RuntimeError, ValueError):
                    pass
            anchors.append((l2_normalize(candidate.embedding), False))
        return anchors

    def _select_windowed_final_candidates(
        self,
        candidates: Sequence[_SpeechCandidate],
        estimated_target: int,
    ) -> list[_SpeechCandidate]:
        """在不超过人数上限的前提下，保留有独立证据的说话人。

        指定了 ``num_speakers`` 时直接取质量最高的前 N 条；否则先满足 ``estimated_target``，
        再按独立性证据继续追加，结果按起始时间排序喵。
        """
        if not candidates:
            return []
        # 上限取候选数与 max_speakers 的较小值，显式 num_speakers 还要再收紧
        limit = min(len(candidates), self.config.max_speakers)
        if self.config.num_speakers > 0:
            limit = min(limit, self.config.num_speakers)
        exclusive_ratios = dict(
            zip(
                (id(candidate) for candidate in candidates),
                _exclusive_energy_ratios(candidates),
                strict=True,
            )
        )
        ranked = sorted(
            candidates,
            key=lambda candidate: _window_candidate_quality(
                candidate,
                exclusive_ratios[id(candidate)],
            ),
            reverse=True,
        )
        # 用户显式指定人数时不再做独立性筛选，直接截断
        if self.config.num_speakers > 0:
            return ranked[:limit]
        # 估计出来的目标人数至少 1 条、至多 limit
        expected = min(max(estimated_target, 1), limit)
        selected: list[_SpeechCandidate] = []
        for candidate in ranked:
            if len(selected) >= limit:
                break
            # 还没凑够目标人数时无条件接收
            if len(selected) < expected:
                selected.append(candidate)
                continue
            # 超过目标人数后，需要至少一条独立证据才能追加
            maximum_waveform = max(
                (
                    _active_waveform_correlation(existing, candidate)
                    for existing in selected
                ),
                default=0.0,
            )
            silhouette = candidate.cluster_silhouette
            # 独立证据：波形不像、独占能量够高，或 silhouette 尚可且波形不算太像
            independent = (
                maximum_waveform < _WINDOWED_DUPLICATE_WAVEFORM_SIMILARITY
                or exclusive_ratios[id(candidate)] >= 0.10
                or (
                    silhouette is not None
                    and silhouette >= 0.15
                    and maximum_waveform < _WINDOWED_MIXED_RESIDUAL_WAVEFORM_SIMILARITY
                )
            )
            if independent:
                selected.append(candidate)
        selected.sort(key=lambda candidate: candidate.start)
        return selected
