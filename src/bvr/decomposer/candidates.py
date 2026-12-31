"""候选语音的分析、去重、串扰门控与最终挑选喵。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..audio import (
    normalize_level,
    rms_dbfs,
)
from ..embedding import (
    l2_normalize,
    weighted_aggregate,
)
from ..timeline import (
    merge_intervals,
)
from ..vad import SpeechSegment
from . import single_vad
from .audio_ops import (
    _fade_regions,
)
from .context import _DecomposerContext
from .types import (
    _SpeechCandidate,
)


class CandidateMixin(_DecomposerContext):
    """负责候选语音的分析、去重、串扰门控与最终挑选的混入类喵。"""

    def _analyze_candidate(
        self, audio: np.ndarray, origin: str
    ) -> _SpeechCandidate | None:
        """把一段波形归一化、分段、评估语音概率并生成候选；不合格就返回 None 喵。"""
        if len(audio) == 0:
            return None
        normalized = normalize_level(
            audio,
            target_rms_dbfs=self._engine_config.target_rms_dbfs,
            peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
        )
        segments = self._segmenter.segments(normalized, self.sample_rate)
        intervals = [
            (
                segment.start_sample / self.sample_rate,
                segment.end_sample / self.sample_rate,
            )
            for segment in segments
        ]
        # 间隙不超过 0.10 秒的语音段并在一起，算整段有效时长
        if origin == single_vad.ORIGIN:
            merged, rendered = single_vad.speech_intervals(
                audio, self.sample_rate, intervals, self.config
            )
        else:
            merged = rendered = merge_intervals(intervals, max_gap_seconds=0.10)
        total_duration = sum(end - start for start, end in merged)
        if total_duration < self.config.min_speaker_track_seconds:
            return None
        # 最多挑 5 秒有效片段拼起来做语音概率判断，省算力
        excerpts = []
        remaining = int(5.0 * self.sample_rate)
        for start, end in merged:
            first = round(start * self.sample_rate)
            last = round(end * self.sample_rate)
            take = min(remaining, last - first)
            if take > 0:
                excerpts.append(normalized[first : first + take])
                remaining -= take
            if remaining <= 0:
                break
        speech_probability = self._speech_probability(np.concatenate(excerpts))
        if (
            speech_probability is None
            or speech_probability < self.config.semantic_speech_threshold
        ):
            return None
        masked = _fade_regions(
            audio, self.sample_rate, merged, fade_ms=self.config.fade_ms
        )
        # 只取被遮罩保留的活跃部分算电平，避免静音拉低整体 RMS
        active = []
        for start, end in merged:
            first = round(start * self.sample_rate)
            last = round(end * self.sample_rate)
            active.append(masked[first:last])
        active_audio = np.concatenate(active) if active else masked
        level = rms_dbfs(active_audio)
        if level is None or level < self.config.min_track_rms_dbfs:
            return None
        embedding = self._embed_track(masked, merged)
        # 保留轻微起音和尾音。上下文不参与时长、电平或声纹判定。
        if rendered != merged:
            masked = _fade_regions(
                audio, self.sample_rate, rendered, fade_ms=self.config.fade_ms
            )
        clips = tuple((start, end, float(speech_probability)) for start, end in rendered)
        return _SpeechCandidate(
            audio=masked,
            clips=clips,
            embedding=embedding,
            confidence=float(speech_probability),
            origins=(origin,),
        )

    def _merge_candidates(
        self, first: _SpeechCandidate, second: _SpeechCandidate
    ) -> _SpeechCandidate:
        """按 50ms 小块逐段取能量更大的那一边，把两个重复候选合并成一个喵。"""
        block = int(0.05 * self.sample_rate)
        merged = np.zeros(max(len(first.audio), len(second.audio)), dtype=np.float32)
        for start in range(0, len(merged), block):
            end = min(len(merged), start + block)
            left = (
                first.audio[start:end]
                if start < len(first.audio)
                else np.zeros(0, dtype=np.float32)
            )
            right = (
                second.audio[start:end]
                if start < len(second.audio)
                else np.zeros(0, dtype=np.float32)
            )
            left_energy = float(np.sum(np.square(left, dtype=np.float64)))
            right_energy = float(np.sum(np.square(right, dtype=np.float64)))
            # 能量相等时保留 left，保证结果确定可复现
            chosen = right if right_energy > left_energy else left
            merged[start : start + len(chosen)] = chosen
        intervals = [(start, end) for start, end, _ in (*first.clips, *second.clips)]
        intervals = merge_intervals(intervals, max_gap_seconds=0.10)
        confidence = max(first.confidence, second.confidence)
        embeddings = [first.embedding, second.embedding]
        # 以各自时长作权重做加权聚合，0.01 秒下限防止除零
        weights = [max(first.duration, 0.01), max(second.duration, 0.01)]
        identity_scores = [
            value
            for value in (first.identity_score, second.identity_score)
            if value is not None
        ]
        return _SpeechCandidate(
            audio=merged,
            clips=tuple((start, end, confidence) for start, end in intervals),
            embedding=weighted_aggregate(embeddings, weights),
            confidence=confidence,
            origins=tuple(dict.fromkeys((*first.origins, *second.origins))),
            identity_needs_vad=first.identity_needs_vad or second.identity_needs_vad,
            speaker_id=first.speaker_id or second.speaker_id,
            display_name=first.display_name or second.display_name,
            identity_score=max(identity_scores) if identity_scores else None,
            identity_ambiguous=(first.identity_ambiguous or second.identity_ambiguous),
            cluster_id=first.cluster_id
            if first.cluster_id is not None
            else second.cluster_id,
            cluster_similarity=max(
                [
                    value
                    for value in (first.cluster_similarity, second.cluster_similarity)
                    if value is not None
                ],
                default=None,
            ),
            competitor_similarity=max(
                [
                    value
                    for value in (
                        first.competitor_similarity,
                        second.competitor_similarity,
                    )
                    if value is not None
                ],
                default=None,
            ),
            crosstalk_gated_seconds=(
                first.crosstalk_gated_seconds + second.crosstalk_gated_seconds
            ),
        )

    def _duplicate_index(
        self, candidate: _SpeechCandidate, existing: list[_SpeechCandidate]
    ) -> int | None:
        """在已有候选里找最像的重复项下标；没有达标重复项就返回 None 喵。"""
        best_index = None
        best_score = self.config.duplicate_similarity
        for index, item in enumerate(existing):
            candidate_is_diarization = any(
                origin.startswith("diarization:") for origin in candidate.origins
            )
            item_is_diarization = any(
                origin.startswith("diarization:") for origin in item.origins
            )
            # 两项都来自 diarization 且聚类不同时，只比 embedding，不算重复
            if (
                candidate_is_diarization
                and item_is_diarization
                and candidate.cluster_id is not None
                and item.cluster_id is not None
                and candidate.cluster_id != item.cluster_id
            ):
                score = float(
                    np.dot(
                        l2_normalize(candidate.embedding),
                        l2_normalize(item.embedding),
                    )
                )
                if score >= best_score:
                    best_score = score
                    best_index = index
                continue
            # 先看波形余弦：几乎一模一样就直接判重，省得再比 embedding
            left = candidate.audio[: min(len(candidate.audio), len(item.audio))]
            right = item.audio[: len(left)]
            wave_norm = float(np.linalg.norm(left) * np.linalg.norm(right))
            if wave_norm > 1e-9:
                waveform_score = float(np.dot(left, right) / wave_norm)
                if waveform_score >= self.config.duplicate_waveform_similarity:
                    return index
            score = float(
                np.dot(l2_normalize(candidate.embedding), l2_normalize(item.embedding))
            )
            if score >= best_score:
                best_score = score
                best_index = index
        return best_index

    def _associate_blind_candidate(
        self,
        candidate: _SpeechCandidate,
        prototypes: dict[int, np.ndarray],
    ) -> int | None:
        """只按原型相似度挂上聚类 id，不做串扰区域门控喵。"""
        if not prototypes:
            return None
        matched = self._match_prototypes(candidate.embedding, prototypes)
        if matched is None:
            return None
        cluster_id, match, _ = matched
        # 整轨相似度不达标的就不硬塞进已有聚类
        if not self._whole_track_matches(match.similarity):
            return None
        candidate.cluster_id = cluster_id
        candidate.cluster_similarity = match.similarity
        candidate.competitor_similarity = match.competitor_similarity
        return cluster_id

    def _store_blind_candidate(
        self,
        candidate: _SpeechCandidate,
        candidates: list[_SpeechCandidate],
        prototypes: dict[int, np.ndarray],
        diarization_cluster_ids: set[int],
        next_cluster_id: int,
    ) -> int:
        """把剥离出的盲候选合并或追加进列表，并维护匿名原型，返回更新后的下一个 id 喵。"""
        duplicate = self._duplicate_index(candidate, candidates)
        if duplicate is None:
            # 新候选没有聚类归属就分配一个新 id 并登记原型
            if candidate.cluster_id is None:
                candidate.cluster_id = next_cluster_id
                prototypes[next_cluster_id] = candidate.embedding
                next_cluster_id += 1
            candidates.append(candidate)
            return next_cluster_id
        existing = candidates[duplicate]
        if candidate.cluster_id is None:
            candidate.cluster_id = existing.cluster_id
        merged = self._merge_candidates(existing, candidate)
        # 只刷新匿名聚类的原型，diarization 的聚类原型不动
        if (
            existing.cluster_id is not None
            and existing.cluster_id not in diarization_cluster_ids
            and existing.cluster_id in prototypes
        ):
            prototypes[existing.cluster_id] = merged.embedding
        candidates[duplicate] = merged
        return next_cluster_id

    def _residual_anchor_score(
        self,
        normalized_residual: np.ndarray,
        segment: SpeechSegment,
    ) -> float:
        """给残差语音段打锚点分：RMS 乘以封顶 3 秒的时长，返回分数喵。"""
        start_sample = segment.start_sample
        end_sample = segment.end_sample
        excerpt = normalized_residual[start_sample:end_sample]
        duration = (end_sample - start_sample) / self.sample_rate
        return float(
            np.sqrt(np.mean(np.square(excerpt, dtype=np.float64))) * min(3.0, duration)
        )

    @staticmethod
    def _is_novel_residual_candidate(
        embedding: np.ndarray,
        seed_candidates: Sequence[_SpeechCandidate],
        *,
        similarity_threshold: float = 0.55,
    ) -> bool:
        """检查该 embedding 是否与所有种子候选都不够像，像不够就是新声音喵。"""
        vector = l2_normalize(embedding)
        for candidate in seed_candidates:
            similarity = float(np.dot(vector, l2_normalize(candidate.embedding)))
            if similarity >= similarity_threshold:
                return False
        return True

    def _select_final_candidates(
        self,
        candidates: Sequence[_SpeechCandidate],
        estimated_target: int,
    ) -> list[_SpeechCandidate]:
        """按时长和置信度排序后选出最终说话人候选，返回排序后的子集喵。"""
        ranked = sorted(
            candidates,
            key=lambda item: (item.duration, item.confidence),
            reverse=True,
        )
        if not ranked:
            return []
        if self.config.num_speakers > 0:
            return ranked[: self.config.num_speakers]
        limit = min(len(ranked), self.config.max_speakers)
        expected = min(max(estimated_target, 1), limit)
        selected = list(ranked[:expected])
        strongest = ranked[0]
        # 额外候选至少要有主轨时长的 30%，且不低于单轨最短时长，才允许加进来
        minimum_extra = max(
            self.config.min_speaker_track_seconds,
            0.30 * strongest.duration,
        )
        selected.extend(
            item for item in ranked[expected:limit] if item.duration >= minimum_extra
        )
        return selected[:limit]
