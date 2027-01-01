"""常规路线的兜底、候选筛选与说话人身份映射喵。"""

from __future__ import annotations

import numpy as np

from ..embedding import l2_normalize
from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .constants import (
    _WINDOWED_GATING_CLEAN_MARGIN,
    _WINDOWED_GATING_CLEAN_SIMILARITY,
    _WINDOWED_GATING_HOP_SECONDS,
    _WINDOWED_GATING_WINDOW_SECONDS,
)
from .context import _DecomposerContext
from .residual_selection import recover_displaced_speaker
from .turn_refinement import split_recurrent_voices
from .types import _ConventionalState, _SpeechCandidate


class SpeechFinalizationMixin(_DecomposerContext):
    """收尾常规语音候选：筛选、门控、聚簇编号以及身份映射。"""

    def _finalize_conventional_candidates(
        self, state: _ConventionalState
    ) -> tuple[list[_SpeechCandidate], np.ndarray, list[str]]:
        """走完常规路线的筛选与编号流程，返回候选列表、残差波形和诊断信息。"""
        self._conventional_progress(0.94, "正在筛选并校验说话人候选")
        # 没有 extractor 时用 diarization 兜底生成候选。
        self._extract_diarization_without_extractor(state)
        windowed_diagnostics = list(
            dict.fromkeys(
                diagnostic
                for candidate in state.candidates
                for diagnostic in candidate.window_diagnostics
            )
        )
        # windowed 路线：先门控，再按目标数筛选并刷新残差；常规路线则只做筛选与可选 diarization 细化。
        if state.using_windowed_separation:
            windowed_diagnostics.extend(self._gate_windowed_candidates(state))
            windowed_candidates_before_selection = len(state.candidates)
            state.candidates = self._select_windowed_final_candidates(
                state.candidates, state.estimated_target
            )
            pruned = windowed_candidates_before_selection - len(state.candidates)
            if pruned:
                windowed_diagnostics.append(
                    f"windowed_final_candidates_pruned:{pruned}"
                )
            self._refresh_residual(state)
        else:
            chosen = self._select_final_candidates(
                state.candidates, state.estimated_target
            )
            restored = recover_displaced_speaker(self, state, chosen)
            # 旧残差仍用于分离和事件判断。普通裁剪未把淘汰的候选放回，
            # 写出时另外核对实际背景。已恢复的候选下方会直接刷新残差。
            self._review_pruned_background = restored is None and len(chosen) < len(
                state.candidates
            )
            state.candidates = restored if restored is not None else chosen
            if state.prefer_diarization_extraction:
                self._refine_diarization_tracks(state)
            if restored is not None:
                self._refresh_residual(state)
        self._assign_unique_cluster_ids(state)
        # 诊断字符串去重后并入 warnings；各类回退计数单独写成一条。
        state.warnings.extend(dict.fromkeys(windowed_diagnostics))
        if state.mismatch_rejections:
            state.warnings.append(
                f"extraction_cluster_mismatch:{state.mismatch_rejections}"
            )
        if state.crosstalk_fallbacks:
            state.warnings.append(
                f"crosstalk_gate_fallbacks:{state.crosstalk_fallbacks}"
            )
        candidates = state.candidates
        self._conventional_progress(0.98, "正在匹配说话人身份")
        state.warnings.extend(self._assign_known_identities(candidates))
        candidates.sort(key=lambda item: item.start)
        self._conventional_progress(1.0, "常规语音分轨完成")
        return candidates, state.residual, state.warnings

    def _refine_diarization_tracks(self, state: _ConventionalState) -> None:
        """对多 clip 的 `diarization+voxlock` 候选按时间拆分反复出现的不同声音。"""
        cfg = self.config
        # 只有自动推断人数、开启盲发现且要求提取一致性时才细化。
        if (
            cfg.num_speakers > 0
            or not cfg.enable_blind_speaker_discovery
            or not cfg.enforce_extraction_consistency
        ):
            return
        for index, candidate in enumerate(list(state.candidates)):
            # 人数已到上限就停；总人数上限决定还能不能继续拆出新说话人。
            if len(state.candidates) >= cfg.max_speakers:
                break
            if len(candidate.clips) < 2 or not any(
                origin.endswith("+voxlock") for origin in candidate.origins
            ):
                continue
            rivals = [
                other.embedding for other in state.candidates if other is not candidate
            ]
            pieces = split_recurrent_voices(
                candidate, rivals, self._embedder.embed, self._engine_config, cfg
            )
            if len(pieces) > 1:
                # 第一片顶替原位，其余追加到末尾。
                state.candidates[index] = pieces[0]
                state.candidates.extend(pieces[1:])

    def _gate_windowed_candidates(self, state: _ConventionalState) -> list[str]:
        """对 windowed 分离得到的候选做串扰门控，返回产生的诊断信息列表。"""
        cfg = self.config
        # 只有一个候选、没开串扰门控或没要求一致性时不处理。
        if not (
            cfg.enforce_extraction_consistency
            and cfg.enable_crosstalk_gating
            and len(state.candidates) > 1
        ):
            return []
        candidates = list(state.candidates)
        anchors = self._build_window_gating_anchors(candidates)
        anchor_vectors = [anchor for anchor, _ in anchors]
        gated_candidates: list[_SpeechCandidate] = []
        clean_anchors_used = 0
        dropped_candidates = 0
        strict_anchor_fallbacks = 0
        fallbacks = 0
        for index, candidate in enumerate(candidates):
            if candidate.embedding.size == 0:
                gated_candidates.append(candidate)
                fallbacks += 1
                continue
            rivals = [
                anchor
                for other_index, anchor in enumerate(anchor_vectors)
                if other_index != index and anchor.size > 0
            ]
            target, clean_anchor = anchors[index]
            if clean_anchor:
                # 干净 anchor 的目标离其他说话人越远，门控阈值就可以定得越严。
                normalized_target = l2_normalize(target)
                normalized_rivals = [l2_normalize(item) for item in rivals]
                target_separation = 1.0 - max(
                    (
                        float(np.dot(normalized_target, rival))
                        for rival in normalized_rivals
                    ),
                    default=0.0,
                )
                strict_similarity = max(
                    cfg.extraction_consistency_threshold,
                    min(
                        _WINDOWED_GATING_CLEAN_SIMILARITY,
                        0.35 + target_separation,
                    ),
                )
                strict_margin = max(
                    cfg.extraction_consistency_margin,
                    min(
                        _WINDOWED_GATING_CLEAN_MARGIN,
                        0.33 * target_separation,
                    ),
                )
                gated = self._gate_candidate_regions(
                    candidate,
                    target,
                    rivals,
                    similarity_threshold=strict_similarity,
                    margin_threshold=strict_margin,
                    window_seconds=_WINDOWED_GATING_WINDOW_SECONDS,
                    hop_seconds=_WINDOWED_GATING_HOP_SECONDS,
                )
                # 门控后太短就退回默认阈值再试一次，同时记一次严格门控回退。
                if gated is None or gated.duration < cfg.min_speaker_track_seconds:
                    gated = self._gate_candidate_regions(candidate, target, rivals)
                    strict_anchor_fallbacks += 1
            else:
                gated = self._gate_candidate_regions(candidate, target, rivals)
            # 干净 anchor 只要求不短于最小轨长；匿名 centroid 还须保留原时长的 55%。
            minimum_kept = (
                cfg.min_speaker_track_seconds
                if clean_anchor
                else max(
                    cfg.min_speaker_track_seconds,
                    0.55 * candidate.duration,
                )
            )
            if gated is not None and gated.duration >= minimum_kept:
                gated.window_evidence = candidate.window_evidence
                gated.window_support = candidate.window_support
                gated.cluster_silhouette = candidate.cluster_silhouette
                gated.window_diagnostics = candidate.window_diagnostics
                gated_candidates.append(gated)
                clean_anchors_used += int(clean_anchor)
            elif clean_anchor:
                dropped_candidates += 1
            else:
                # 模型没法安全分开时，原样保留门控前的候选，避免因为匿名 centroid 碰巧像别人就删掉真说话人。
                gated_candidates.append(candidate)
                fallbacks += 1
        # 全部候选都被门控掉太不正常，整体放弃门控并恢复原列表。
        if not gated_candidates:
            state.candidates = candidates
            state.crosstalk_fallbacks += len(candidates)
            return []
        state.candidates = gated_candidates
        state.crosstalk_fallbacks += fallbacks
        diagnostics: list[str] = []
        if clean_anchors_used:
            diagnostics.append(f"windowed_clean_gating_anchors:{clean_anchors_used}")
        if strict_anchor_fallbacks:
            diagnostics.append(
                f"windowed_strict_gate_fallbacks:{strict_anchor_fallbacks}"
            )
        if dropped_candidates:
            diagnostics.append(f"windowed_gate_dropped_candidates:{dropped_candidates}")
        return diagnostics

    def _refresh_residual(self, state: _ConventionalState) -> None:
        """从缩放后的 mix 里减掉所有候选音频，刷新连续存放的 float32 残差。"""
        residual = state.mixture_scaled.copy()
        for candidate in state.candidates:
            residual -= candidate.audio
        state.residual = np.ascontiguousarray(residual, dtype=np.float32)

    def _extract_diarization_without_extractor(self, state: _ConventionalState) -> None:
        """在没有 extractor 时，直接用 diarization 段淡入淡出拼出候选并更新残差。"""
        cfg = self.config
        diarization = state.diarization
        # 已经有 extractor 或根本没有 diarization 就什么都不做。
        if self._extractor is not None or diarization is None:
            return
        # 按每个说话人最早出现的段排序，保证候选顺序稳定。
        for speaker, segments in sorted(
            diarization.by_speaker().items(),
            key=lambda item: min(seg.start for seg in item[1]),
        ):
            # 总时长不够最小轨长的说话人直接跳过。
            if (
                sum(segment.duration for segment in segments)
                < cfg.min_speaker_track_seconds
            ):
                continue
            intervals = [(segment.start, segment.end) for segment in segments]
            proposed = _fade_regions(
                state.mixture_scaled,
                self.sample_rate,
                intervals,
                fade_ms=cfg.fade_ms,
            )
            candidate = self._analyze_candidate(proposed, f"diarization:{speaker}")
            if candidate is None:
                continue
            candidate.cluster_id = speaker
            # 若已有该说话人的 prototype，顺手记录相似度与最强竞争者。
            target = state.prototypes.get(speaker)
            if target is not None:
                rivals = [
                    vector
                    for item_id, vector in state.prototypes.items()
                    if item_id != speaker
                ]
                similarity, competitor, _ = self._target_match(
                    candidate.embedding, target, rivals
                )
                candidate.cluster_similarity = similarity
                candidate.competitor_similarity = competitor
            state.candidates.append(candidate)
        # 合并所有 diarization 段成语音掩码，从 mix 中扣除后作为兜底残差。
        union = merge_intervals(
            [(segment.start, segment.end) for segment in diarization.segments]
        )
        speech_mask = _fade_regions(
            state.mixture_scaled,
            self.sample_rate,
            union,
            fade_ms=cfg.fade_ms,
        )
        state.residual = state.mixture_scaled - speech_mask

    def _assign_unique_cluster_ids(self, state: _ConventionalState) -> None:
        """保证每个 diarization cluster 只归一条候选，冲突者重新分配新编号。"""
        # 先为每个 cluster 选出得分最高的候选：相似度优先，其次是时长。
        cluster_winners: dict[int, tuple[tuple[float, float], int]] = {}
        for candidate in state.candidates:
            if candidate.cluster_id is None:
                continue
            score = (
                candidate.cluster_similarity
                if candidate.cluster_similarity is not None
                else -1.0,
                candidate.duration,
            )
            current = cluster_winners.get(candidate.cluster_id)
            if current is None or score > current[0]:
                cluster_winners[candidate.cluster_id] = (score, id(candidate))
        used_clusters: set[int] = set()
        # 按起始时间遍历：胜者保留原 cluster_id，其余候选分配全新编号并清掉相似度。
        for candidate in sorted(state.candidates, key=lambda item: item.start):
            current_cluster = candidate.cluster_id
            winner = (
                cluster_winners.get(current_cluster)
                if current_cluster is not None
                else None
            )
            if (
                current_cluster is not None
                and current_cluster not in used_clusters
                and winner is not None
                and winner[1] == id(candidate)
            ):
                used_clusters.add(current_cluster)
                continue
            candidate.cluster_id = state.next_cluster_id
            state.next_cluster_id += 1
            candidate.cluster_similarity = None
            candidate.competitor_similarity = None
