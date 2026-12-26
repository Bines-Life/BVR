"""SepFormer 三路前端、echo 合并以及闭掩码抽取喵。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.signal import correlate

from ..audio import (
    remove_dc,
)
from ..embedding import (
    l2_normalize,
)
from .constants import _SEPARATOR_FULL_PASS_MAX_SECONDS
from .context import _DecomposerContext
from .types import (
    _SpeechCandidate,
)


class SepFormerInitialMixin(_DecomposerContext):
    """负责 SepFormer 三路前端、echo 合并和闭掩码抽取这一块喵。"""

    def _separate_initial_speakers(
        self,
        mixture: np.ndarray,
        prototypes: dict[int, np.ndarray],
        diarization_cluster_ids: set[int],
        estimated_target: int,
        next_cluster_id: int,
    ) -> tuple[
        np.ndarray,
        list[_SpeechCandidate],
        int,
        set[int],
        int,
        bool,
    ]:
        """初始分离的总入口：长音频直接走滑窗，短音频按配置走连续前端或 gated 前端喵。"""
        if len(mixture) > round(_SEPARATOR_FULL_PASS_MAX_SECONDS * self.sample_rate):
            return self._separate_initial_speakers_windowed(mixture, next_cluster_id)
        if self.config.continuous_sepformer_stems:
            return self._separate_initial_speakers_continuous(
                mixture,
                prototypes,
                diarization_cluster_ids,
                estimated_target,
                next_cluster_id,
            )
        return self._separate_initial_speakers_gated(
            mixture,
            prototypes,
            diarization_cluster_ids,
            estimated_target,
            next_cluster_id,
        )

    def _separate_initial_speakers_windowed(
        self,
        mixture: np.ndarray,
        next_cluster_id: int,
    ) -> tuple[
        np.ndarray,
        list[_SpeechCandidate],
        int,
        set[int],
        int,
        bool,
    ]:
        """对长音频直接做滑窗分离，避免把整段音频塞进 SepFormer 撑爆内存喵。"""
        if self._blind_separator is None:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        candidates, silhouette = self._separate_speakers_in_windows(
            mixture,
            progress_span=(0.20, 0.30),
        )
        if not candidates:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        candidates, silhouette = self._retry_windowed_variants(
            mixture,
            candidates,
            silhouette,
        )
        if not candidates:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        for candidate in candidates:
            candidate.cluster_id = next_cluster_id
            next_cluster_id += 1
        residual = mixture.copy()
        for candidate in candidates:
            residual = residual - candidate.audio
        return residual, candidates, next_cluster_id, set(), 0, False

    @staticmethod
    def _lagged_waveform_correlation(
        first: np.ndarray,
        second: np.ndarray,
        sample_rate: int,
        *,
        min_lag_seconds: float = 0.025,
        max_lag_seconds: float = 0.60,
    ) -> float:
        """返回在非零、类似回声的延迟处的归一化互相关峰值；默认延迟范围 0.025～0.60 秒喵。"""
        length = min(len(first), len(second))
        if length <= 1 or sample_rate <= 0:
            return 0.0
        left = remove_dc(first[:length]).astype(np.float64)
        right = remove_dc(second[:length]).astype(np.float64)
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator <= 1e-12:
            return 0.0
        min_lag = max(1, round(min_lag_seconds * sample_rate))
        max_lag = min(length - 1, round(max_lag_seconds * sample_rate))
        if min_lag > max_lag:
            return 0.0
        values = correlate(left, right, mode="full", method="fft")
        center = len(right) - 1
        # 避开零延迟附近的峰，只取正、负两个方向的滞后区间
        negative = values[max(0, center - max_lag) : max(0, center - min_lag + 1)]
        positive = values[
            min(len(values), center + min_lag) : min(len(values), center + max_lag + 1)
        ]
        peaks = [
            float(np.max(np.abs(side))) for side in (negative, positive) if len(side)
        ]
        return max(peaks, default=0.0) / denominator

    @classmethod
    def _group_echo_speaker_stems(
        cls,
        ranked: Sequence[tuple[int, float, _SpeechCandidate]],
        raw_stems: Sequence[np.ndarray],
        sample_rate: int,
    ) -> list[list[tuple[int, float, _SpeechCandidate]]]:
        """把含有同一个人延迟拷贝的活跃路合并成一组，返回分组列表喵。

        重叠很重时，不同的两个说话人也可能声纹相近或零延迟相关很高。真正说明两个掩码只是
        同一个人的直达声和反射声的，是稳定的非零滞后波形峰再加上相近的声纹。
        """
        # 并查集：parent[i] 存 i 的父节点，路径压缩在 find 里做
        parent = list(range(len(ranked)))

        def find(index: int) -> int:
            """查 index 所在集合的根节点，顺便压缩路径喵。"""
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(left: int, right: int) -> None:
            """把 left 和 right 所在的两个集合合并，根挂到 left 的根下面喵。"""
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parent[right_root] = left_root

        vectors = [l2_normalize(item[2].embedding) for item in ranked]
        for left in range(len(ranked)):
            for right in range(left + 1, len(ranked)):
                similarity = float(np.dot(vectors[left], vectors[right]))
                # 声纹相似度不到 0.75 直接跳过，连看滞后相关的必要都没有
                if similarity < 0.75:
                    continue
                lagged = cls._lagged_waveform_correlation(
                    raw_stems[ranked[left][0]],
                    raw_stems[ranked[right][0]],
                    sample_rate,
                )
                # 非零滞后峰值 >= 0.20 就认为是同一个声音的 echo
                if lagged >= 0.20:
                    union(left, right)

        grouped: dict[int, list[tuple[int, float, _SpeechCandidate]]] = {}
        for position, item in enumerate(ranked):
            grouped.setdefault(find(position), []).append(item)
        return list(grouped.values())

    def _recover_distinct_stems(
        self,
        selected: list[tuple[int, float, _SpeechCandidate]],
        alternatives: list[tuple[int, float, _SpeechCandidate]],
    ) -> list[tuple[int, float, _SpeechCandidate]]:
        """只有当两个视图都能把某条额外掩码跟所有已保留声音区分开时，才留下它喵。"""
        anchors = []
        for _, _, candidate in selected:
            views = self._stem_identity_views(candidate)
            # 已选中的候选自己都不稳定，就别乱加人了
            if views is None:
                return []
            anchors.append(views)
        extra: list[tuple[int, float, _SpeechCandidate]] = []
        for item in alternatives:
            if len(selected) + len(extra) >= self.config.max_speakers:
                break
            views = self._stem_identity_views(item[2])
            if views is None:
                continue
            own = float(views[0] @ views[1])
            # 新候选跟任一 anchor 的最大相似度，加上 match_margin 后仍不小于两者自身稳定性，就算重复
            if any(
                float(np.max(views @ other.T)) + self._engine_config.match_margin
                >= min(own, float(other[0] @ other[1]))
                for other in anchors
            ):
                continue
            extra.append(item)
            anchors.append(views)
        return extra

    def _separate_initial_speakers_gated(
        self,
        mixture: np.ndarray,
        prototypes: dict[int, np.ndarray],
        diarization_cluster_ids: set[int],
        estimated_target: int,
        next_cluster_id: int,
    ) -> tuple[
        np.ndarray,
        list[_SpeechCandidate],
        int,
        set[int],
        int,
        bool,
    ]:
        """在 residual 发现之前盲分离出最多三路，返回 (残差, 候选列表, 新 cluster_id, 覆盖的 cluster, crosstalk 回退次数, 是否发生 echo 合并)喵。

        SepFormer-Libri3Mix 可不是说话人计数器：它永远吐三路，人少的时候会有静音或冗余的掩码。
        所以先用与混音的相关性挑出活跃路，再参考独立 diarization 证据决定截断还是扩人，
        只有选中的路才会按幅度拟合回混音，后面才交给 VoxLock 做 residual recovery。
        """
        if self._blind_separator is None:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        raw_stems = self._blind_separator.separate(mixture)
        mixture64 = remove_dc(mixture).astype(np.float64)
        mixture_norm = float(np.linalg.norm(mixture64))
        if mixture_norm <= 1e-12:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        correlations: list[float] = []
        rms_values: list[float] = []
        for stem in raw_stems:
            centered = remove_dc(stem).astype(np.float64)
            rms_values.append(float(np.sqrt(np.mean(centered * centered))))
            correlations.append(
                abs(float(np.dot(centered, mixture64)))
                / max(1e-12, float(np.linalg.norm(centered)) * mixture_norm)
            )
        max_rms = max(rms_values, default=0.0)
        # gated 前端的活跃标准更严：相关 >= 0.50 且能量 >= 最强路的 20%
        active_indices = [
            index
            for index, (correlation, rms) in enumerate(zip(correlations, rms_values))
            if correlation >= 0.50 and rms >= 0.20 * max_rms
        ]
        if not active_indices:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        origin = "sepformer:sepformer_3mix"
        analyzed: list[tuple[int, float, _SpeechCandidate]] = []
        for index in active_indices:
            candidate = self._analyze_candidate(raw_stems[index], origin)
            if candidate is not None:
                analyzed.append((index, correlations[index], candidate))
        if not analyzed:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        # 各活跃路 embedding 两两余弦的最大值，用来判断是否存在两路像同一个人
        normalized = [l2_normalize(item[2].embedding) for item in analyzed]
        max_pair_similarity = 0.0
        for left in range(len(normalized)):
            for right in range(left + 1, len(normalized)):
                max_pair_similarity = max(
                    max_pair_similarity,
                    float(np.dot(normalized[left], normalized[right])),
                )

        active_count = len(analyzed)
        explicit = self.config.num_speakers > 0
        base_count = self.config.num_speakers if explicit else estimated_target
        analyzed_correlations = [item[1] for item in analyzed]
        # 活跃路之间相关性的均衡度，越接近 1 说明三路都同样强
        correlation_balance = (
            min(analyzed_correlations) / max(analyzed_correlations)
            if analyzed_correlations and max(analyzed_correlations) > 1e-12
            else 1.0
        )
        # 决定保留几路：明确人数优先；其次估计人数 >= 3 取满 3 路；
        # 三路活跃时看估计人数、相关性均衡度和最大两两相似度综合判断；其余按 base_count 截断
        if explicit:
            desired = min(self.config.num_speakers, active_count)
        elif base_count >= 3:
            desired = min(3, active_count)
        elif active_count == 3:
            if (
                base_count <= 1
                and correlation_balance >= 0.75
                and max_pair_similarity < 0.80
            ):
                desired = 3
            elif base_count <= 1:
                desired = 1
            elif correlation_balance >= 0.75 or max_pair_similarity < 0.80:
                desired = 3
            else:
                desired = min(2, base_count)
        elif base_count <= 1:
            desired = 1
        else:
            desired = min(max(base_count, 1), active_count)
        desired = max(1, min(desired, active_count))

        # 按“相关度 × 能量”降序排，并列时比时长
        ranked = sorted(
            analyzed,
            key=lambda item: (
                item[1] * rms_values[item[0]],
                item[2].duration,
            ),
            reverse=True,
        )
        # 明确人数时不合并 echo 组，每路各算一个人；否则先按延迟回声分组
        if explicit:
            groups = [[item] for item in ranked]
        else:
            groups = self._group_echo_speaker_stems(ranked, raw_stems, self.sample_rate)
        # 组数比路数少，说明发生了 echo 合并，标志位要往上报
        echo_collapse = len(groups) < len(ranked)
        selected_groups = groups[:desired]
        recovered_indices: set[int] = set()
        # 只有当人数未定、启用了盲发现和一致性检查、没发生 echo 合并、且还有空位时，
        # 才尝试把边缘候选（相关 0.35～0.50）救回来
        if (
            not explicit
            and self.config.enable_blind_speaker_discovery
            and self.config.enforce_extraction_consistency
            and not echo_collapse
            and len(selected_groups) < min(self.config.max_speakers, len(raw_stems))
        ):
            alternatives = [group[0] for group in groups[desired:]]
            for index, (correlation, rms) in enumerate(zip(correlations, rms_values)):
                # 没到活跃标准但相关不算太低的边缘路，作为备选
                if 0.35 <= correlation < 0.50 and rms >= 0.20 * max_rms:
                    candidate = self._analyze_candidate(raw_stems[index], origin)
                    if candidate is not None:
                        alternatives.append((index, correlation, candidate))
            if alternatives:
                alternatives.sort(
                    key=lambda item: item[1] * rms_values[item[0]], reverse=True
                )
                extra = self._recover_distinct_stems(
                    [group[0] for group in selected_groups], alternatives
                )
                recovered_indices.update(index for index, _, _ in extra)
                selected_groups.extend([item] for item in extra)
        selected_items = [item for group in selected_groups for item in group]
        selected_indices = [item[0] for item in selected_items]
        stem_matrix = np.stack(
            [raw_stems[index] for index in selected_indices], axis=1
        ).astype(np.float64)
        # 对混音做最小二乘，求每个选中路的幅度系数
        coefficients, *_ = np.linalg.lstsq(
            stem_matrix, mixture.astype(np.float64), rcond=None
        )
        coefficient_by_index = {
            index: float(coefficient)
            for index, coefficient in zip(selected_indices, coefficients)
        }

        residual = mixture.copy()
        candidates: list[_SpeechCandidate] = []
        covered_clusters: set[int] = set()
        crosstalk_fallbacks = 0
        for group in selected_groups:
            # 单路直接用它的系数；echo 组则把组内各路按各自系数加权求和后当一个声音
            if len(group) == 1:
                index = group[0][0]
                scaled = (raw_stems[index] * coefficient_by_index[index]).astype(
                    np.float32
                )
            else:
                combined = np.zeros(len(mixture), dtype=np.float64)
                for index, _, _ in group:
                    combined += (
                        raw_stems[index].astype(np.float64)
                        * coefficient_by_index[index]
                    )
                scaled = combined.astype(np.float32)
            candidate = self._analyze_candidate(scaled, origin)
            if candidate is None:
                continue
            candidate, matched_cluster, gated_ok = self._align_blind_candidate(
                candidate, prototypes
            )
            # 这一组是通过 voiceprint recovery 额外救回来的，给 origins 打个标
            if group[0][0] in recovered_indices:
                candidate.origins = (
                    *candidate.origins,
                    "sepformer:voiceprint_recovery",
                )
            # gated_ok 为 True 记覆盖到的 cluster，为 False 记一次 crosstalk 回退
            if gated_ok is True and matched_cluster is not None:
                covered_clusters.add(matched_cluster)
            elif gated_ok is False:
                crosstalk_fallbacks += 1
            residual = residual - candidate.audio
            next_cluster_id = self._store_blind_candidate(
                candidate,
                candidates,
                prototypes,
                diarization_cluster_ids,
                next_cluster_id,
            )
        if not candidates:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        return (
            residual,
            candidates,
            next_cluster_id,
            covered_clusters,
            crosstalk_fallbacks,
            echo_collapse,
        )
