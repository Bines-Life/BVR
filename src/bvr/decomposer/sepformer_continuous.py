"""用于混响或噪声录音的连续 SepFormer 前端喵。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import (
    normalize_level,
    remove_dc,
)
from ..embedding import (
    extract_windows,
    mean_pairwise_cosine,
)
from .context import _DecomposerContext
from .types import (
    _SpeechCandidate,
)


class SepFormerContinuousMixin(_DecomposerContext):
    """负责混响或噪声录音下的连续 SepFormer 前端喵。"""

    def _separate_initial_speakers_continuous(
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
        """在 residual 发现之前先盲分离出最多三路，返回 (残差, 候选列表, 新 cluster_id, 覆盖的 cluster, crosstalk 回退次数, 标志位)喵。

        SepFormer-Libri3Mix 可不是说话人计数器：它永远吐三路，人少的时候会有静音或冗余的掩码。
        所以先用与混音的相关性挑出活跃路，再参考独立 diarization 证据决定截断还是扩人，
        只有选中的路才会按幅度拟合回混音，后面才交给 VoxLock 做 residual recovery。
        """
        # 没有盲分离器就原样返回，标志位为 False 表示没做事
        if self._blind_separator is None:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        raw_stems = self._blind_separator.separate(mixture)
        mixture64 = remove_dc(mixture).astype(np.float64)
        mixture_norm = float(np.linalg.norm(mixture64))
        # 混音能量近乎为零时后面全都没意义，直接返回
        if mixture_norm <= 1e-12:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        correlations: list[float] = []
        rms_values: list[float] = []
        consistencies: list[float] = []
        for stem in raw_stems:
            centered = remove_dc(stem).astype(np.float64)
            rms_values.append(float(np.sqrt(np.mean(centered * centered))))
            # 该路与混音的去直流余弦相关性（取绝对值），衡量它对混音解释了多少
            correlations.append(
                abs(float(np.dot(centered, mixture64)))
                / max(1e-12, float(np.linalg.norm(centered)) * mixture_norm)
            )
            normalized_stem = normalize_level(
                stem,
                target_rms_dbfs=self._engine_config.target_rms_dbfs,
                peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
            )
            windows = extract_windows(
                self._embedder,
                normalized_stem,
                self._engine_config,
            )
            # 同一路内各窗口 embedding 的平均两两余弦，低说明这路内容前后不一致
            consistencies.append(
                mean_pairwise_cosine([window.embedding for window in windows])
                if windows
                else 0.0
            )
        max_rms = max(rms_values, default=0.0)
        max_correlation = max(correlations, default=0.0)
        # 各路相关性的均衡度：最弱路 / 最强路，太小说明某路可能是假的
        correlation_balance = (
            min(correlations) / max_correlation if max_correlation > 1e-12 else 1.0
        )
        sorted_rms = sorted(rms_values)
        median_rms = sorted_rms[len(sorted_rms) // 2] if sorted_rms else 0.0
        # 活跃路的判定：能量 >= 最大路的 7%，且（相关 >= 0.50 或一致性 >= 0.55）；
        # 另外排除那种“相关性不均衡 + 能量偏大 + 一致性差 + 旁边还有至少两路”的伪路
        active_indices = [
            index
            for index, (correlation, rms, consistency) in enumerate(
                zip(correlations, rms_values, consistencies)
            )
            if rms >= 0.07 * max_rms
            and (correlation >= 0.50 or consistency >= 0.55)
            and not (
                correlation_balance < 0.60
                and rms >= max(1.5 * median_rms, 0.5 * max_rms)
                and consistency < 0.50
                and sum(
                    other_rms >= 0.08 * max_rms
                    for other_index, other_rms in enumerate(rms_values)
                    if other_index != index
                )
                >= 2
            )
        ]
        if not active_indices:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        # 这条来源标记会写进候选的 origins，方便上层追溯是 SepFormer 3mix 直接给的
        origin = "sepformer:sepformer_3mix"
        analyzed: list[tuple[int, float, _SpeechCandidate]] = []
        analyzed_by_index: dict[int, _SpeechCandidate] = {}
        for index in active_indices:
            candidate = self._analyze_separated_stem(raw_stems[index], origin)
            if candidate is not None:
                analyzed.append((index, correlations[index], candidate))
                analyzed_by_index[index] = candidate
        if not analyzed:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        active_count = len(analyzed)
        # num_speakers > 0 表示用户写明了人数，此时最多取那么多人
        explicit = self.config.num_speakers > 0
        if explicit:
            desired = min(self.config.num_speakers, active_count)
        else:
            # 活跃路筛选故意跟 diarization 的人数无关。混响和 babble 会在分离前就把槽位聚类搅乱，
            # 而 SepFormer 仍能给出连贯的活跃流。diarization 只用来关联身份，不拿来删掉已分离的人。
            desired = active_count
        # 至少留 1 人，也不超过活跃路数
        desired = max(1, min(desired, active_count))

        # 按“相关度 × 能量”排序，并列时看时长，取前 desired 路
        ranked = sorted(
            analyzed,
            key=lambda item: (
                item[1] * rms_values[item[0]],
                item[2].duration,
            ),
            reverse=True,
        )[:desired]
        selected_indices = [item[0] for item in ranked]
        stem_matrix = np.stack(
            [raw_stems[index] for index in selected_indices], axis=1
        ).astype(np.float64)
        # 用最小二乘求选中各路在混音里的增益，拟合回接近原始幅度
        coefficients, *_ = np.linalg.lstsq(
            stem_matrix, mixture.astype(np.float64), rcond=None
        )

        residual = mixture.copy()
        candidates: list[_SpeechCandidate] = []
        covered_clusters: set[int] = set()
        crosstalk_fallbacks = 0
        for index, coefficient in zip(selected_indices, coefficients):
            base_candidate = analyzed_by_index[index]
            candidate = replace(
                base_candidate,
                audio=(base_candidate.audio * float(coefficient)).astype(np.float32),
            )
            matched_cluster = self._associate_blind_candidate(candidate, prototypes)
            if matched_cluster is not None:
                covered_clusters.add(matched_cluster)
            # 最终输出保留连续的那一路，但算残差时用 VAD/prototype 把关后的视图。
            # 这样渲染出的 track 能保留混响尾巴，同时说话人之间的泄漏仍留给后面的
            # VoxLock 去处理干净的 4 人以上混音。
            removal_audio = candidate.audio
            removal_view = self._analyze_candidate(candidate.audio, origin)
            if removal_view is not None:
                removal_view, removal_cluster, gate_state = self._align_blind_candidate(
                    removal_view, prototypes
                )
                removal_audio = removal_view.audio
                # gate_state 为 True 说明有对应 cluster；为 False 记一次 crosstalk 回退
                if gate_state is True and removal_cluster is not None:
                    covered_clusters.add(removal_cluster)
                elif gate_state is False:
                    crosstalk_fallbacks += 1
            residual = residual - removal_audio
            # 还没归到 cluster 的候选新开一个 cluster_id，并把它的 embedding 当原型
            if candidate.cluster_id is None:
                candidate.cluster_id = next_cluster_id
                prototypes[next_cluster_id] = candidate.embedding
                next_cluster_id += 1
            # 前端既然已经挑出了彼此不同的活跃流，就把它们当作各自独立的假设保留。
            # 波形/embedding 去重的启发式是给迭代式 VoxLock 输出用的；用在这里会把
            # 带混响、embedding 彼此靠近的说话人合并掉。
            candidates.append(candidate)
        if not candidates:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        return (
            residual,
            candidates,
            next_cluster_id,
            covered_clusters,
            crosstalk_fallbacks,
            False,
        )
