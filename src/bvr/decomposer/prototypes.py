"""diarization 原型、候选 embedding 与身份映射喵。

负责给每个说话人算原型、给 track 抽声纹，以及把 gallery 里认出来的人名分配回去。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..audio import (
    normalize_level,
    rms_dbfs,
)
from ..embedding import (
    extract_windows,
    l2_normalize,
    weighted_aggregate,
)
from ..errors import BvrError
from ..gallery import GallerySearchSnapshot, decide_match
from ..semantic import SemanticAssessor
from ..separation import (
    DiarizationResult,
    DiarizationSegment,
)
from ..speaker_clustering import (
    PrototypeMatch,
    match_to_prototypes,
)
from ..timeline import (
    merge_intervals,
)
from ..types import RecognitionStatus, SemanticAssessment
from .audio_ops import _BOUNDED_EMBED_MAX_SECONDS
from .context import _DecomposerContext
from .types import (
    _SpeechCandidate,
)


class PrototypeMixin(_DecomposerContext):
    """负责 diarization 原型、候选 embedding 与身份映射这一块的能力喵。"""

    def _speech_probability(self, audio: np.ndarray) -> float | None:
        """返回这段音频是语音的概率；没装语义模型时就当作 1.0。"""
        if self._semantic is None:
            return 1.0
        if isinstance(self._semantic, SemanticAssessor):
            return self._semantic._speech_probability_or_none(audio, self.sample_rate)
        assessment = self._semantic.assess(audio, self.sample_rate)
        return (
            None
            if assessment == SemanticAssessment()
            else assessment.speech_probability
        )

    def _embed_track(
        self, audio: np.ndarray, intervals: Sequence[tuple[float, float]]
    ) -> np.ndarray:
        """按给定区间提取声纹并加权聚合；整段够短且语音占比够高时直接用全上下文一次 embed 喵。"""
        embeddings = []
        weights = []
        normalized = normalize_level(
            audio,
            target_rms_dbfs=self._engine_config.target_rms_dbfs,
            peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
        )
        merged = merge_intervals(intervals)
        covered_samples = sum(
            max(
                0,
                min(len(audio), round(end * self.sample_rate))
                - max(0, round(start * self.sample_rate)),
            )
            for start, end in merged
        )
        # 先算区间覆盖了多少样本，得到语音占比，再决定走全上下文还是逐窗口
        speech_ratio = covered_samples / len(audio) if len(audio) else 0.0
        full_context_limit = min(
            self._engine_config.full_context_max_seconds,
            _BOUNDED_EMBED_MAX_SECONDS,
        )
        if (
            self._engine_config.use_full_context_embedding
            and len(audio) <= round(full_context_limit * self.sample_rate)
            and speech_ratio >= self._engine_config.min_full_context_speech_ratio
        ):
            return self._embedder.embed(normalized, self.sample_rate)
        for start, end in merged:
            first = max(0, min(len(audio), round(start * self.sample_rate)))
            last = max(first, min(len(audio), round(end * self.sample_rate)))
            if last <= first:
                continue
            windows = extract_windows(
                self._embedder, normalized[first:last], self._engine_config
            )
            for window in windows:
                embeddings.append(window.embedding)
                weights.append(window.weight)
        if not embeddings:
            raise BvrError("无法从人声片段提取声纹")
        return weighted_aggregate(embeddings, weights)

    def _build_reference(
        self,
        mixture: np.ndarray,
        segments: Sequence[DiarizationSegment],
    ) -> np.ndarray | None:
        """从最长的片段开始裁，凑满 `reference_seconds` 秒的参考音频；不足 3 秒就循环补齐喵。"""
        chunks = []
        remaining = int(self.config.reference_seconds * self.sample_rate)
        # 按片段时长降序取，信息量大的优先
        for segment in sorted(segments, key=lambda item: item.duration, reverse=True):
            first = max(0, round(segment.start * self.sample_rate))
            last = min(len(mixture), round(segment.end * self.sample_rate))
            take = min(remaining, last - first)
            if take <= 0:
                continue
            chunks.append(mixture[first : first + take])
            remaining -= take
            if remaining <= 0:
                break
        if not chunks:
            return None
        reference = np.concatenate(chunks).astype(np.float32)
        # VoxLock 需要至少 3 秒的 reference，短了就整段循环拼接到 3 秒
        minimum = int(3.0 * self.sample_rate)
        if len(reference) < minimum:
            reference = np.tile(reference, int(np.ceil(minimum / len(reference))))[
                :minimum
            ]
        return np.ascontiguousarray(reference, dtype=np.float32)

    @staticmethod
    def _solo_segments(
        segments: Sequence[DiarizationSegment], speaker: int
    ) -> list[DiarizationSegment]:
        """把某个说话人的片段挖掉所有与其他说话人重叠的部分，只留独占段（>= 0.25 秒）喵。"""
        blockers = [
            (segment.start, segment.end)
            for segment in segments
            if segment.speaker != speaker
        ]
        solo: list[DiarizationSegment] = []
        for segment in segments:
            if segment.speaker != speaker:
                continue
            pieces = [(segment.start, segment.end)]
            # 用每个重叠区间去切当前剩余片段，一段可能被切成左右两截
            for block_start, block_end in blockers:
                next_pieces: list[tuple[float, float]] = []
                for start, end in pieces:
                    if block_end <= start or block_start >= end:
                        next_pieces.append((start, end))
                        continue
                    if block_start > start:
                        next_pieces.append((start, block_start))
                    if block_end < end:
                        next_pieces.append((block_end, end))
                pieces = next_pieces
            solo.extend(
                DiarizationSegment(start, end, speaker)
                for start, end in pieces
                if end - start >= 0.25
            )
        return solo

    def _diarization_prototypes(
        self, mixture: np.ndarray, diarization: DiarizationResult
    ) -> dict[int, np.ndarray]:
        """给每个说话人算一个声纹原型；独占时长不足 0.5 秒或电平太低（< -50 dBFS）就跳过喵。"""
        by_speaker = diarization.by_speaker()
        segments = diarization.segments
        prototypes: dict[int, np.ndarray] = {}
        # 按说话人首次出现的 start 排序，保证原型顺序稳定
        for speaker, rows in sorted(
            by_speaker.items(),
            key=lambda item: min(segment.start for segment in item[1]),
        ):
            solo = self._solo_segments(segments, speaker)
            if sum(item.duration for item in solo) < 0.5:
                continue
            reference = self._build_reference(mixture, solo)
            # 电平低于 -50 dBFS 的参考基本是底噪，embed 出来也是垃圾；rms_dbfs 返回 None 时按 -120 算
            if reference is None or (rms_dbfs(reference) or -120.0) < -50.0:
                continue
            normalized = normalize_level(
                reference,
                target_rms_dbfs=self._engine_config.target_rms_dbfs,
                peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
            )
            try:
                prototypes[int(speaker)] = self._embedder.embed(
                    normalized, self.sample_rate
                )
            except (BvrError, ValueError):
                continue
        return prototypes

    @staticmethod
    def _extraction_diarization(
        diarization: DiarizationResult | None,
    ) -> DiarizationResult | None:
        """返回给抽取阶段用的 diarization，只保留可靠片段，不用被重分配的短槽位覆盖锚点喵。"""
        if diarization is None or not diarization.reliable_segments:
            return diarization
        # 重新分配的短槽位能改善 diarization 时间线，但不该改写抽取 track 用的高质量锚点。
        return DiarizationResult(
            segments=diarization.reliable_segments,
            num_speakers=diarization.num_speakers,
            cluster_centroids=diarization.cluster_centroids,
            clustering=diarization.clustering,
            reliable_segments=diarization.reliable_segments,
            raw_segments=diarization.raw_segments,
        )

    @staticmethod
    def _match_prototypes(
        embedding: np.ndarray, prototypes: dict[int, np.ndarray]
    ) -> tuple[int, PrototypeMatch, int | None] | None:
        """把 embedding 匹配到最佳原型，返回 (cluster_id, 匹配结果, 竞争者 cluster_id) 喵。"""
        if not prototypes:
            return None
        # 先固定排序，再用下标映射回原始 cluster_id
        cluster_ids = sorted(prototypes)
        match = match_to_prototypes(
            embedding, [prototypes[cluster_id] for cluster_id in cluster_ids]
        )
        if match is None:
            return None
        cluster_id = cluster_ids[match.index]
        competitor_id = (
            cluster_ids[match.competitor_index]
            if match.competitor_index is not None
            else None
        )
        return cluster_id, match, competitor_id

    def _match_passes_consistency(
        self, similarity: float, margin: float | None
    ) -> bool:
        """检查匹配是否满足抽取一致性：相似度达阈值且领先幅度不小于 margin 喵。"""
        if not self.config.enforce_extraction_consistency:
            return True
        if similarity < self.config.extraction_consistency_threshold:
            return False
        return not (
            margin is not None and margin < self.config.extraction_consistency_margin
        )

    def _whole_track_matches(self, similarity: float) -> bool:
        """整条 track 的相似度是否达到抽取一致性阈值；没开这项检查时恒为真喵。"""
        if not self.config.enforce_extraction_consistency:
            return True
        return similarity >= self.config.extraction_consistency_threshold

    def _target_match(
        self,
        embedding: np.ndarray,
        target: np.ndarray,
        rivals: Sequence[np.ndarray],
    ) -> tuple[float, float | None, float | None]:
        """算 embedding 与目标的余弦相似度、与最强竞争者的相似度以及两者差值喵。"""
        vector = l2_normalize(embedding)
        similarity = float(np.dot(vector, l2_normalize(target)))
        if not rivals:
            return similarity, None, None
        normalized_rivals = [l2_normalize(item) for item in rivals]
        rival_similarity = max(
            float(np.dot(vector, rival)) for rival in normalized_rivals
        )
        return similarity, rival_similarity, similarity - rival_similarity

    def _stem_identity_views(self, candidate: _SpeechCandidate) -> np.ndarray | None:
        """分别取 speech 片段的头、尾各拼一段做 embedding，不受中间静音影响喵。

        头尾两次结果相似度低于 `match_threshold` 就认为不稳定，返回 None；成功时返回 2xN 的向量数组。
        """
        rate = self.sample_rate
        spans = merge_intervals((start, end) for start, end, _ in candidate.clips)
        pieces = [
            candidate.audio[max(0, round(start * rate)) : max(0, round(end * rate))]
            for start, end in spans
        ]
        # 每段最多取 3 秒，且不超过总时长的一半，保证头尾两段互不重叠
        count = min(3 * rate, sum(len(piece) for piece in pieces) // 2)
        cfg = self._engine_config
        if count < round(cfg.min_speech_seconds * rate):
            return None
        views = []
        for tail in (False, True):
            excerpt_parts = []
            remaining = count
            # tail=True 时从后往前取每段的尾部，最后再反转回正序
            for piece in reversed(pieces) if tail else pieces:
                take = min(remaining, len(piece))
                excerpt_parts.append(
                    piece[len(piece) - take :] if tail else piece[:take]
                )
                remaining -= take
                if not remaining:
                    break
            excerpt = np.concatenate(excerpt_parts[::-1] if tail else excerpt_parts)
            speech = normalize_level(
                excerpt,
                target_rms_dbfs=cfg.target_rms_dbfs,
                peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
            )
            try:
                views.append(l2_normalize(self._embedder.embed(speech, rate)))
            except (BvrError, RuntimeError, ValueError):
                return None
        vectors = np.stack(views)
        # 头尾两次 embedding 自己都对不上，说明这段声纹不稳定，宁可不用
        if float(vectors[0] @ vectors[1]) < cfg.match_threshold:
            return None
        return vectors

    def _track_identity_embedding(
        self, candidate: _SpeechCandidate
    ) -> np.ndarray | None:
        """用真正会被导出的音频，在 gallery 的 embedding 空间里算 track 身份向量喵。"""
        cfg = self._identity_config
        same_model = self._identity_embedder is self._embedder
        # 两个 embedder 是同一个模型且没启用新式全上下文时，候选自带的 embedding 就能直接用
        if same_model and (
            not cfg.use_full_context_embedding or cfg.legacy_raw_context
        ):
            return candidate.embedding
        intervals = merge_intervals((s, e) for s, e, _ in candidate.clips)
        pieces = []
        if candidate.identity_needs_vad:
            # 连续估计里夹杂了语音以外的静音和分离残留，而渲染 clip 覆盖整个项目，
            # 所以这种候选必须先用 VAD 重新切出真正的语音段。
            normalized = normalize_level(
                candidate.audio,
                target_rms_dbfs=cfg.target_rms_dbfs,
                peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
            )
            for segment in self._segmenter.segments(normalized, self.sample_rate):
                pieces.append(
                    candidate.audio[segment.start_sample : segment.end_sample]
                )
        else:
            for start, end in intervals:
                first = max(0, round(start * self.sample_rate))
                last = min(len(candidate.audio), round(end * self.sample_rate))
                if last > first:
                    pieces.append(candidate.audio[first:last])
        count = sum(len(piece) for piece in pieces)
        # 语音太短就不够格；同模型且非 VAD 候选还能退回候选自己的 embedding
        if count < round(cfg.min_speech_seconds * self.sample_rate):
            return (
                candidate.embedding
                if same_model and count and not candidate.identity_needs_vad
                else None
            )
        # 够短就用全上下文一次 embed，长音频则逐窗口加权聚合
        full_context_limit = min(
            cfg.full_context_max_seconds,
            _BOUNDED_EMBED_MAX_SECONDS,
        )
        if cfg.use_full_context_embedding and count <= round(
            full_context_limit * self.sample_rate
        ):
            speech = normalize_level(
                np.concatenate(pieces),
                target_rms_dbfs=cfg.target_rms_dbfs,
                peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
            )
            return self._identity_embedder.embed(speech, self.sample_rate)
        # 长录音和只认窗口的 gallery 要保留各自 clip 边界，别把两个无关片段拼进同一个窗口喵。
        windows = [
            win
            for piece in pieces
            for win in extract_windows(self._identity_embedder, piece, cfg)
        ]
        return weighted_aggregate(
            [win.embedding for win in windows], [win.weight for win in windows]
        )

    def _assign_known_identities(
        self,
        candidates: list[_SpeechCandidate],
        *,
        snapshot: GallerySearchSnapshot | None = None,
    ) -> list[str]:
        """在 gallery 里查候选的说话人身份，成功就写回 `speaker_id` 等字段，返回告警列表喵。"""
        if snapshot is None:
            snapshot = self._gallery_snapshot
        gallery = snapshot if snapshot is not None else self._gallery
        if gallery is None:
            return []
        claims: dict[str, list[tuple[float, str, _SpeechCandidate]]] = {}
        unavailable = 0
        for candidate in candidates:
            # 先清空旧身份，每次分配都是从头来，避免残留上一次的标注
            candidate.speaker_id = candidate.display_name = None
            candidate.identity_score = None
            candidate.identity_model = None
            candidate.identity_ambiguous = False
            if not candidate.embedding.size:
                continue
            try:
                embedding = self._track_identity_embedding(candidate)
            except (BvrError, RuntimeError, ValueError):
                embedding = None
            if embedding is None:
                unavailable += 1
                continue
            rows = gallery.search(embedding, top_k=2)
            candidate.identity_model = self._identity_config.embedding_model
            decision = decide_match(rows, self._identity_config)
            # 识别成功先记成 claim，等整个循环结束再统一裁决重名冲突
            if decision.status is RecognitionStatus.IDENTIFIED:
                top = rows[0]
                claims.setdefault(top["speaker_id"], []).append(
                    (float(top["score"]), top["display_name"], candidate)
                )
            elif decision.status is RecognitionStatus.AMBIGUOUS:
                candidate.identity_ambiguous = True

        # 匿名分离已经做完了，这里只裁决竞争的名额，不丢音频也不改 cluster 的分配。
        for speaker_id, matches in claims.items():
            matches.sort(key=lambda item: item[0], reverse=True)
            score, name, best = matches[0]
            # 只有一个人认领，或者第一名领先第二名不少于 match_margin，才把名字给第一名
            if len(matches) == 1 or (
                score > matches[1][0]
                and score - matches[1][0] >= self._identity_config.match_margin
            ):
                best.speaker_id = speaker_id
                best.display_name = name
                best.identity_score = score
                matches = matches[1:]
            # 剩下没抢到名字的都标成 ambiguous
            for _, _, candidate in matches:
                candidate.identity_ambiguous = True
        ambiguous = sum(candidate.identity_ambiguous for candidate in candidates)
        warnings = [f"ambiguous_speaker_identities:{ambiguous}"] if ambiguous else []
        if unavailable:
            warnings.append(f"track_identity_embedding_unavailable:{unavailable}")
        return warnings
