"""给初始几路没分到的说话人做 SepFormer residual 二次回收喵。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import (
    remove_dc,
)
from .context import _DecomposerContext
from .types import (
    _SpeechCandidate,
)


class SepFormerRecoveryMixin(_DecomposerContext):
    """负责给初始几路漏掉的说话人做 SepFormer residual 二次回收喵。"""

    def _recover_speakers_with_sepformer(
        self,
        residual: np.ndarray,
        candidates: list[_SpeechCandidate],
        prototypes: dict[int, np.ndarray],
        diarization_cluster_ids: set[int],
        next_cluster_id: int,
    ) -> tuple[
        np.ndarray,
        list[_SpeechCandidate],
        int,
        set[int],
        int,
    ]:
        """初始三路已经占满时，对 residual 再跑一遍 SepFormer 捞漏掉的人喵。"""
        separator = getattr(self, "_blind_separator", None)
        # 没有分离器或者残差为空，返回 5 元组，表示这轮什么也没回收
        if separator is None or len(residual) == 0:
            return residual, candidates, next_cluster_id, set(), 0
        residual64 = remove_dc(residual).astype(np.float64)
        residual_norm = float(np.linalg.norm(residual64))
        # 残差能量几乎为零，不用再分
        if residual_norm <= 1e-12:
            return residual, candidates, next_cluster_id, set(), 0
        raw_stems = separator.separate(residual)
        correlations: list[float] = []
        rms_values: list[float] = []
        for stem in raw_stems:
            centered = remove_dc(stem).astype(np.float64)
            rms_values.append(float(np.sqrt(np.mean(centered * centered))))
            # 各 residual 路与残差本身的余弦相关性
            correlations.append(
                abs(float(np.dot(centered, residual64)))
                / max(1e-12, float(np.linalg.norm(centered)) * residual_norm)
            )
        max_rms = max(rms_values, default=0.0)
        origin = "sepformer:residual_pass"
        analyzed: list[tuple[int, float, _SpeechCandidate]] = []
        analyzed_by_index: dict[int, _SpeechCandidate] = {}
        for index, (correlation, rms) in enumerate(zip(correlations, rms_values)):
            # 相关 >= 0.50、能量 >= 最强路 15% 才算有效；再要求它跟已有候选不像（相似 >= 0.65 就丢）
            if correlation < 0.50 or rms < 0.15 * max_rms:
                continue
            candidate = self._analyze_separated_stem(raw_stems[index], origin)
            if candidate is None:
                continue
            if not self._is_novel_residual_candidate(
                candidate.embedding,
                candidates,
                similarity_threshold=0.65,
            ):
                continue
            analyzed.append((index, correlation, candidate))
            analyzed_by_index[index] = candidate
        if not analyzed:
            return residual, candidates, next_cluster_id, set(), 0

        # 最多还能新增的人数 = max_speakers - 当前已有候选数
        selected = analyzed[: max(0, self.config.max_speakers - len(candidates))]
        if not selected:
            return residual, candidates, next_cluster_id, set(), 0
        matrix = np.stack([raw_stems[item[0]] for item in selected], axis=1).astype(
            np.float64
        )
        # 对残差做最小二乘，拟合选中各路的增益
        coefficients, *_ = np.linalg.lstsq(
            matrix, residual.astype(np.float64), rcond=None
        )
        updated_residual = residual.copy()
        covered_clusters: set[int] = set()
        crosstalk_fallbacks = 0
        for (index, _, _), coefficient in zip(selected, coefficients):
            base_candidate = analyzed_by_index[index]
            candidate = replace(
                base_candidate,
                audio=(base_candidate.audio * float(coefficient)).astype(np.float32),
            )
            # 先过 VAD/prototype 网关：True 记录覆盖到的 cluster，False 累计 crosstalk 回退
            candidate, matched_cluster, gate_state = self._align_blind_candidate(
                candidate, prototypes
            )
            if gate_state is True and matched_cluster is not None:
                covered_clusters.add(matched_cluster)
            elif gate_state is False:
                crosstalk_fallbacks += 1
            # 无论网关怎么判，都从残差里扣掉这一路；再存进候选池并可能开新 cluster
            updated_residual = updated_residual - candidate.audio
            next_cluster_id = self._store_blind_candidate(
                candidate,
                candidates,
                prototypes,
                diarization_cluster_ids,
                next_cluster_id,
            )
        return (
            updated_residual,
            candidates,
            next_cluster_id,
            covered_clusters,
            crosstalk_fallbacks,
        )
