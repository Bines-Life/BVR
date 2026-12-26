"""盲残差剥离与以 diarization 为锚点的语音提取喵。"""

from __future__ import annotations

from ..audio import normalize_level, rms_dbfs
from ..separation import DiarizationSegment
from .context import _DecomposerContext
from .types import _ConventionalState, _SpeechCandidate


class SpeechPeelingMixin(_DecomposerContext):
    """从残差和 diarization 锚点里继续挖出剩余的说话人。"""

    def _residual_identity_supported(
        self, state: _ConventionalState, candidate: _SpeechCandidate
    ) -> bool:
        """判断残差里冒出的新候选是否有足够身份依据，可以单独给它一个新说话人 ID。"""
        seeds = state.frontend_candidates
        if len(seeds) < 3:
            return True
        # 和前端已有候选太像的残差候选不收。
        if not self._is_novel_residual_candidate(candidate.embedding, seeds):
            return False
        # 指定了人数、目标数没超过种子数、或没要求一致性时，无需额外复核。
        if (
            self.config.num_speakers > 0
            or state.estimated_target > len(seeds)
            or not self.config.enforce_extraction_consistency
        ):
            return True
        # 残差失真可能让一个已知声音对所有 seed 的余弦都偏低，所以要先确认这声音可复现，再建新 ID。
        return self._stem_identity_views(candidate) is not None

    def _run_blind_peeling(self, state: _ConventionalState) -> None:
        """反复提取残差里的主导声音并扣减，直到没有可用语音或达到尝试上限。"""
        cfg = self.config
        if not (
            self._extractor is not None
            and cfg.enable_blind_speaker_discovery
            and state.allow_voxlock_residual
        ):
            return
        # 候选池允许比 max_speakers 多留 2 个位置，搜索次数也封顶在 10 次。
        pool_limit = cfg.max_speakers + 2
        # 搜索用单独的 `search_residual`：被拒的提案仍会扣除，避免反复提同一段，同时保留给下游。
        search_residual = state.residual
        attempts = 0
        max_attempts = min(cfg.max_speakers + 2, 10)
        # 盲剥离先提取主导声音：先对到匿名 prototype 并门控掉不一致区域，再从残差中减去。
        while attempts < max_attempts and len(state.candidates) < pool_limit:
            attempts += 1
            self._conventional_progress(
                0.64 + 0.16 * min(1.0, attempts / max_attempts),
                f"盲剥离 {attempts}/{max_attempts}",
            )
            # 残差 RMS 低于 -48 dBFS 视为没东西可挖。
            residual_level = rms_dbfs(search_residual)
            if residual_level is None or residual_level < -48.0:
                break
            if not self._has_unresolved_speech(search_residual):
                break
            proposed = self._extractor.extract(search_residual, reference=None)
            candidate = self._analyze_candidate(proposed, "voxlock:blind_peel")
            if candidate is None:
                break
            candidate, matched_cluster, gated_ok = self._align_blind_candidate(
                candidate, state.prototypes
            )
            if gated_ok is False:
                state.crosstalk_fallbacks += 1
            # 只减掉被接受的候选语音；直接减原始提案会把门控成别人串扰的区域也抹掉，下一轮就挖不到了。
            search_residual = search_residual - candidate.audio
            if not self._residual_identity_supported(state, candidate):
                continue
            if gated_ok is True and matched_cluster is not None:
                state.covered_clusters.add(matched_cluster)
            state.residual = state.residual - candidate.audio
            state.next_cluster_id = self._store_blind_candidate(
                candidate,
                state.candidates,
                state.prototypes,
                state.diarization_cluster_ids,
                state.next_cluster_id,
            )

        # 自动注册只会挑开头附近一个够响的窗口；所以要从未访问过的残差 VAD 锚点重新播种，
        # 才能找回后面出现或声音更小的参与者。
        tried_anchors: set[int] = set()
        while attempts < max_attempts and len(state.candidates) < pool_limit:
            # 每次重新归一化残差再跑 VAD，扣减后的电平分布会变。
            normalized_residual = normalize_level(
                search_residual,
                target_rms_dbfs=self._engine_config.target_rms_dbfs,
                peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
            )
            vad_segments = self._segmenter.segments(
                normalized_residual, self.sample_rate
            )
            # 用未尝试过的 VAD 段里得分最高的当锚点，按起始采样点去重。
            options = [
                segment
                for segment in vad_segments
                if segment.end_sample > segment.start_sample
                and segment.start_sample not in tried_anchors
            ]
            if not options:
                break
            scored_options = [
                (
                    self._residual_anchor_score(normalized_residual, segment),
                    segment,
                )
                for segment in options
            ]
            anchor = max(scored_options, key=lambda item: item[0])[1]
            tried_anchors.add(anchor.start_sample)
            attempts += 1
            self._conventional_progress(
                0.64 + 0.16 * min(1.0, attempts / max_attempts),
                f"盲剥离 {attempts}/{max_attempts}",
            )
            reference = self._build_reference(
                search_residual,
                # 把锚点视作单人 diarization 段，借它构造 prompt 参考。
                [
                    DiarizationSegment(
                        start=anchor.start_sample / self.sample_rate,
                        end=anchor.end_sample / self.sample_rate,
                        speaker=0,
                    )
                ],
            )
            if reference is None:
                continue
            proposed = self._extractor.extract(search_residual, reference=reference)
            candidate = self._analyze_candidate(proposed, "voxlock:residual_anchor")
            if candidate is None:
                continue
            candidate, matched_cluster, gated_ok = self._align_blind_candidate(
                candidate, state.prototypes
            )
            if gated_ok is False:
                state.crosstalk_fallbacks += 1
            search_residual = search_residual - candidate.audio
            if not self._residual_identity_supported(state, candidate):
                continue
            if gated_ok is True and matched_cluster is not None:
                state.covered_clusters.add(matched_cluster)
            state.residual = state.residual - candidate.audio
            state.next_cluster_id = self._store_blind_candidate(
                candidate,
                state.candidates,
                state.prototypes,
                state.diarization_cluster_ids,
                state.next_cluster_id,
            )

    def _extract_diarization_candidates(self, state: _ConventionalState) -> None:
        """以 diarization 中尚未覆盖的说话人为锚点，逐个从残差里提取语音候选。"""
        # 有 extractor、有 diarization、候选数没满，且允许残差提取或优先 diarization 提取。
        if not (
            self._extractor is not None
            and state.diarization is not None
            and len(state.candidates) < state.target_count
            and (state.allow_voxlock_residual or state.prefer_diarization_extraction)
        ):
            return
        assert state.reference_diarization is not None
        cfg = self.config
        all_segments = list(state.reference_diarization.segments)
        # 按每个说话人最早出现的时间排序处理。
        ordered = sorted(
            state.reference_diarization.by_speaker().items(),
            key=lambda item: min(seg.start for seg in item[1]),
        )
        for index, (speaker, segments) in enumerate(ordered, 1):
            self._conventional_progress(
                0.84 + 0.06 * index / max(1, len(ordered)),
                f"提取说话人 {index}/{len(ordered)}",
            )
            # 候选已满或该说话人已在其他候选里覆盖过，直接继续。
            if len(state.candidates) >= state.target_count:
                break
            if speaker in state.covered_clusters:
                continue
            solo = self._solo_segments(all_segments, speaker)
            # 该说话人独占段不足 0.5 秒，锚点太薄不可靠。
            if sum(item.duration for item in solo) < 0.5:
                continue
            reference = self._build_reference(state.residual, solo)
            # 参考低于 -50 dBFS（缺失时按 -120 计）说明残差里根本没这个人。
            if reference is None or (rms_dbfs(reference) or -120.0) < -50.0:
                continue
            proposed = self._extractor.extract(state.residual, reference=reference)
            candidate = self._analyze_candidate(
                proposed, f"diarization:{speaker}+voxlock"
            )
            if candidate is None:
                continue
            target = state.prototypes.get(speaker)
            if target is not None:
                rivals = [
                    vector
                    for item_id, vector in state.prototypes.items()
                    if item_id != speaker
                ]
                similarity, competitor, _margin = self._target_match(
                    candidate.embedding, target, rivals
                )
                candidate.cluster_id = speaker
                candidate.cluster_similarity = similarity
                candidate.competitor_similarity = competitor
                # 整轨相似度不达标就记为 mismatch 并拒收，防止张冠李戴。
                if not self._whole_track_matches(similarity):
                    state.mismatch_rejections += 1
                    continue
                # 用同说话人 prototype 做区域门控，保留够长的部分，否则记一次回退。
                gated = self._gate_candidate_regions(candidate, target, rivals)
                minimum_kept = max(
                    cfg.min_speaker_track_seconds,
                    0.55 * candidate.duration,
                )
                if gated is not None and gated.duration >= minimum_kept:
                    candidate = gated
                else:
                    state.crosstalk_fallbacks += 1
            else:
                candidate.cluster_id = speaker
            # 前端已有至少 3 个候选时，残差候选必须足够新颖才收。
            if len(
                state.frontend_candidates
            ) >= 3 and not self._is_novel_residual_candidate(
                candidate.embedding, state.frontend_candidates
            ):
                continue
            state.residual = state.residual - candidate.audio
            state.covered_clusters.add(speaker)
            # 与已有候选重复就合并，不重复占位。
            duplicate = self._duplicate_index(candidate, state.candidates)
            if duplicate is None:
                state.candidates.append(candidate)
                continue
            existing = state.candidates[duplicate]
            if existing.cluster_id is None:
                candidate.cluster_id = speaker
            merged = self._merge_candidates(existing, candidate)
            # 非 diarization 自建的 cluster 合并后要同步更新 prototype 向量。
            if (
                existing.cluster_id is not None
                and existing.cluster_id not in state.diarization_cluster_ids
                and existing.cluster_id in state.prototypes
            ):
                state.prototypes[existing.cluster_id] = merged.embedding
            state.candidates[duplicate] = merged
