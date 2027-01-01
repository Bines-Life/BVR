"""Music-first 分解路线：先把人声和伴奏分开，再做 turn 分组与 overlap 检测喵。"""

from __future__ import annotations

import sqlite3
from dataclasses import replace

import numpy as np

from ..audio import (
    normalize_level,
)
from ..errors import BvrError, ModelError
from ..soundscape import (
    SoundscapeAnalyzer,
)
from ..timeline import (
    merge_intervals,
)
from .audio_ops import (
    _fade_regions,
)
from .constants import (
    _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO,
    _MUSIC_FIRST_MAX_RECONSTRUCTION_ERROR,
    _MUSIC_FIRST_MIN_ACTIVITY_SECONDS,
    _MUSIC_FIRST_MIN_DIARIZATION_OVERLAP_SECONDS,
    _MUSIC_FIRST_MIN_MUSIC_EVIDENCE_RATIO,
    _MUSIC_FIRST_MIN_MUSIC_EVIDENCE_SECONDS,
)
from .context import _DecomposerContext
from .gallery_pair import recover_short_gallery_tracks
from .music_first_activity import (
    _add_isolated_quiet_speech_activity,
    _classify_vocal_regions,
    _detect_vocal_activity,
    _fit_music_stems,
    _merge_classified_vocal_regions,
    _pad_classified_vocal_regions,
)
from .music_first_grouping import _group_music_first_turns
from .music_first_turns import (
    _has_speaker_overlap,
    _signal_residual_ratio,
    _split_music_first_speech_regions,
)
from .music_gap_warning import MusicGapAnalyzer
from .spoken_music import spoken_turn
from .types import (
    _MusicFirstState,
    _SpeechCandidate,
)


class _MusicFirstSeparationError(ModelError):
    """预分离推理失败，可退回常规语音路径并单独保留告警。"""


class MusicFirstMixin(_DecomposerContext):
    """Music-first 分解路线的 mixin，负责把整段 mixture 拆成 speech candidate 和残差喵。"""

    def _extract_music_first_speech_tracks(
        self, mixture_scaled: np.ndarray
    ) -> tuple[list[_SpeechCandidate], np.ndarray, list[str]] | None:
        """在 speech diarization 之前先把 vocals 从伴奏里分出来喵。

        只有当整段 mixture 里存在持续的 music 证据、并且拟合出的两条 stem
        能准确重建原 mixture 时才会用 Spleeter。纯语音录音就老老实实走原来的
        SepFormer 与 VoxLock 路线，才不是本喵偷懒呢。
        """
        cfg = self.config
        music = getattr(self, "_music", None)
        semantic = getattr(self, "_semantic", None)
        embedder = getattr(self, "_embedder", None)
        # 缺少分离模型、没开相关开关或者输入为空，直接放弃这条路喵。
        if (
            music is None
            or semantic is None
            or embedder is None
            or not cfg.enable_music_separation
            or len(mixture_scaled) == 0
        ):
            return None
        sample_rate = int(getattr(self, "sample_rate", 16000))
        duration = len(mixture_scaled) / float(sample_rate)
        self._progress_update("speech", 0.02, "正在扫描音乐与语音")

        def scan_progress(done: int, total: int) -> None:
            """把语义帧扫描进度映射到语音阶段的 2%~8%喵。"""
            self._progress_update(
                "speech",
                0.02 + 0.06 * done / max(1, total),
                f"扫描音频帧 {done}/{total}",
            )

        analyzer_type = MusicGapAnalyzer if cfg.single == "all" else SoundscapeAnalyzer
        analyzer = analyzer_type(
            semantic,
            window_seconds=cfg.event_window_seconds,
            hop_seconds=cfg.event_hop_seconds,
            confidence_threshold=cfg.event_threshold,
            progress=scan_progress,
        )
        mixture_frames = tuple(analyzer.frames(mixture_scaled, sample_rate))
        strong_music_seconds = 0.0
        strong_music_scores: list[float] = []
        # 逐帧取 music 和 singing 里较大的那个，达到 0.50 才算强音乐帧喵。
        for frame in mixture_frames:
            scores = dict(frame.scores)
            evidence = max(scores.get("music", 0.0), scores.get("singing", 0.0))
            if evidence >= 0.50:
                strong_music_seconds += frame.end - frame.start
                strong_music_scores.append(evidence)
        # 强音乐时长的门槛取绝对值与整段时长占比里较大的那个，哼。
        required_music_seconds = max(
            _MUSIC_FIRST_MIN_MUSIC_EVIDENCE_SECONDS,
            duration * _MUSIC_FIRST_MIN_MUSIC_EVIDENCE_RATIO,
        )
        if strong_music_seconds < required_music_seconds:
            self._progress_update("speech", 0.08, "未检出持续音乐，转用常规分轨")
            return None
        # 区分模型异常和证据不足，让常规路径也能报告预分离失败。
        self._progress_update("speech", None, "正在分离人声与伴奏")
        try:
            raw_vocals, raw_accompaniment = music.separate(mixture_scaled, sample_rate)
        except (ModelError, OSError, RuntimeError, ValueError) as exc:
            self._progress_update("speech", 0.09, "音乐分离失败，转用常规分轨")
            raise _MusicFirstSeparationError(type(exc).__name__) from exc
        fitted = _fit_music_stems(mixture_scaled, raw_vocals, raw_accompaniment)
        if fitted is None:
            self._progress_update("speech", 0.09, "音乐分离拟合失败，转用常规分轨")
            return None
        vocals_scaled, accompaniment_scaled, reconstruction_error = fitted
        # 原始 Spleeter stem 已经拟合完，长音频下没必要继续占着两份整轨副本喵。
        del raw_vocals, raw_accompaniment, fitted
        # 重建误差超标说明两条 stem 解释不了原 mixture，宁可不用喵。
        if reconstruction_error > _MUSIC_FIRST_MAX_RECONSTRUCTION_ERROR:
            self._progress_update("speech", 0.09, "音乐分离误差偏大，转用常规分轨")
            return None
        self._progress_update("speech", 0.12, "正在检测人声活动")
        # 先粗检人声活动，再补回孤立轻声短句，最后看总时长够不够继续。
        activity = _detect_vocal_activity(
            vocals_scaled, accompaniment_scaled, sample_rate
        )
        activity = _add_isolated_quiet_speech_activity(
            activity,
            vocals_scaled,
            accompaniment_scaled,
            mixture_frames,
            sample_rate,
        )
        if sum(end - start for start, end in activity) < max(
            _MUSIC_FIRST_MIN_ACTIVITY_SECONDS,
            cfg.min_speaker_track_seconds,
        ):
            return None
        # 按语义分数把活动段分成 speech、vocal_music、other 三类；阈值故意抬高一点防误判喵。
        classified = _classify_vocal_regions(
            activity,
            mixture_frames,
            speech_threshold=max(0.50, cfg.semantic_speech_threshold),
            event_threshold=max(0.35, cfg.event_threshold),
        )
        merged_regions = _merge_classified_vocal_regions(classified)
        padded_regions = _pad_classified_vocal_regions(
            merged_regions,
            padding=cfg.diarization_boundary_padding_seconds,
            duration=duration,
        )
        self._progress_update("speech", 0.16, "正在识别人声区域")
        # 活动检测本身已经带了保守的帧级保护，这里别再把整段静音/音乐保护算进 speech clip；
        # 不然短 turn 会从伴奏里就开始，人声还没出来呢，杂鱼。
        speech_regions = [
            (region, region.start, region.end)
            for region in merged_regions
            if region.kind == "speech"
        ]
        # 长 speech 区间里可能藏着换人，交给相似度切分试着把两个说话人拆开喵。
        if speech_regions:
            self._progress_update("speech", None, "正在按说话人切分人声")
            speech_regions = _split_music_first_speech_regions(
                speech_regions,
                vocals_scaled,
                accompaniment_scaled,
                embedder,
                self._engine_config,
                sample_rate,
                similarity_threshold=cfg.music_first_speaker_similarity,
            )
        self._progress_update("speech", 0.22, "正在整理人声片段")
        vocal_music_regions = [
            (region, start, end)
            for region, start, end in padded_regions
            if region.kind == "vocal_music"
        ]
        unclassified_regions = [
            (region, start, end)
            for region, start, end in padded_regions
            if region.kind == "other"
        ]
        vocal_music_intervals = tuple(
            (start, end) for _, start, end in vocal_music_regions
        )
        # vocal_music 段直接从 vocals stem 里 fade 出来，不走 diarizer 喵。
        vocal_music_audio = _fade_regions(
            vocals_scaled,
            sample_rate,
            vocal_music_intervals,
            fade_ms=cfg.fade_ms,
        )
        # 音乐区间从 mixture 各帧重新收集：music 或 singing 达到阈值才算，合并间隔放宽到 1 秒以上。
        music_intervals = tuple(
            merge_intervals(
                [
                    (frame.start, frame.end)
                    for frame in mixture_frames
                    if max(
                        dict(frame.scores).get("music", 0.0),
                        dict(frame.scores).get("singing", 0.0),
                    )
                    >= max(0.35, cfg.event_threshold)
                ],
                max_gap_seconds=max(1.0, cfg.event_hop_seconds * 1.5),
                min_duration_seconds=cfg.min_event_track_seconds,
            )
        )
        # 一个音乐区间都没凑出来时，就拿 vocal_music 区间兜底，总比空着强。
        if not music_intervals:
            music_intervals = vocal_music_intervals
        # 按片段时长加权算 vocal_music 的平均置信度，没有片段就记 0。
        vocal_music_confidence = (
            sum(
                region.confidence * (end - start)
                for region, start, end in vocal_music_regions
            )
            / max(
                1e-9,
                sum(end - start for _, start, end in vocal_music_regions),
            )
            if vocal_music_regions
            else 0.0
        )
        unclassified_intervals = tuple(
            (start, end) for _, start, end in unclassified_regions
        )
        # 未分类的人声活动只记一条 warning，让下游知道有东西没归位，但不抛错喵。
        warnings: list[str] = []
        unclassified_seconds = sum(end - start for start, end in unclassified_intervals)
        if unclassified_seconds > 0.0:
            warnings.append(
                f"unclassified_vocal_activity_seconds={unclassified_seconds:.3f}"
            )

        # 只把人声 stem 里属于 speech 的区间 fade 出来，后面送给 diarizer 或分组器。
        speech_vocal_scaled = _fade_regions(
            vocals_scaled,
            sample_rate,
            [(start, end) for _, start, end in speech_regions],
            fade_ms=cfg.fade_ms,
        )
        route = "turn_grouping"
        candidates: list[_SpeechCandidate] = []
        overlap_residual_ratio: float | None = None
        unresolved_overlap = False
        conservative_embedding_fallbacks = 0
        # diarizer 是可选的，没有它就只能靠后面的 turn 分组，别硬来。
        diarizer = getattr(self, "_diarizer", None)
        overlap_detected = False
        observed_speech = False
        # 有 diarizer 也有 speech 区间时才跑重叠检测，process 抛异常就当作没检测到喵。
        if diarizer is not None and speech_regions:
            self._progress_update("speech", None, "正在检测说话人重叠")
            try:
                overlap_result = diarizer.process(
                    normalize_level(
                        speech_vocal_scaled,
                        target_rms_dbfs=self._engine_config.target_rms_dbfs,
                        peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
                    ),
                    sample_rate,
                )
                # 优先看 raw_segments，缺了再退回 segments。
                raw_segments = (
                    overlap_result.raw_segments
                    if overlap_result.raw_segments
                    else overlap_result.segments
                )
                overlap_detected = _has_speaker_overlap(
                    raw_segments,
                    _MUSIC_FIRST_MIN_DIARIZATION_OVERLAP_SECONDS,
                )
                observed_speech = bool(raw_segments)
            except (BvrError, OSError, RuntimeError, ValueError):
                overlap_detected = False
        self._progress_update("speech", 0.26, "重叠检测完成，正在整理说话人轨")
        # 检测到两个说话人重叠：先走常规 overlap separation，成功就给 candidate 补上来源标记喵。
        if overlap_detected:
            self._speech_progress_span = (0.28, 0.62)
            self._progress_update("speech", 0.28, "检测到重叠，正在分离重叠说话人")
            conventional = self._extract_conventional_speech_tracks(speech_vocal_scaled)
            conventional_candidates, _, conventional_warnings = conventional
            if conventional_candidates:
                candidates = [
                    replace(
                        candidate,
                        origins=tuple(
                            dict.fromkeys(
                                (*candidate.origins, "spleeter:music_first_vocals")
                            )
                        ),
                    )
                    for candidate in conventional_candidates
                ]
                warnings.extend(conventional_warnings)
                route = "overlap_separation"
                # 把所有 candidate 的音频加起来，和 speech_vocal_scaled 比残差比例。
                extracted_speech = np.zeros_like(speech_vocal_scaled)
                for candidate in candidates:
                    extracted_speech += candidate.audio
                overlap_residual_ratio = _signal_residual_ratio(
                    speech_vocal_scaled, extracted_speech
                )
                # 残差太大说明还有语音漏在背景里，标记未解决并记 warning。
                if overlap_residual_ratio > _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO:
                    unresolved_overlap = True
                    warnings.append("possible_unresolved_speech_in_background")
            else:
                unresolved_overlap = True
                warnings.append("possible_unresolved_overlap")
            self._progress_update("speech", 0.64, "重叠分离完成，正在整理分轨")

        # overlap 没走通或者压根没检测到重叠，就回到 turn 分组这条路喵。
        if not candidates:
            self._progress_update("speech", None, "正在按说话人分组")
            candidates, turn_warnings, conservative_embedding_fallbacks = (
                _group_music_first_turns(
                    speech_regions,
                    vocals_scaled,
                    accompaniment_scaled,
                    embedder,
                    self._engine_config,
                    cfg,
                    sample_rate,
                )
            )
            self._progress_update("speech", 0.67, "说话人分组完成")
            warnings.extend(turn_warnings)
            if getattr(self, "_gallery", None) is not None:
                warnings.extend(self._assign_known_identities(candidates))
            candidates.sort(key=lambda item: item.start)
        # 开了 gallery 引导且盲分离器可用时，试着用 gallery 配对恢复短轨；出异常只记 warning。
        if (
            cfg.gallery_guided
            and candidates
            and self._gallery is not None
            and self._blind_separator is not None
        ):
            self._progress_update("speech", None, "正在匹配声纹")
            try:
                # 音乐路线只比较原型，不引入常规引导路线的单条注册样本。
                profiles = self._gallery_snapshot
                if profiles is None:
                    profiles = self._gallery.search_snapshot()
                elif profiles.enrollments:
                    profiles = replace(profiles, enrollments=())
                pair = recover_short_gallery_tracks(
                    self,
                    speech_vocal_scaled,
                    candidates,
                    profiles,
                    allow_turn_merges=route == "turn_grouping",
                    allow_dense=False,
                )
            except (
                BvrError,
                OSError,
                RuntimeError,
                ValueError,
                sqlite3.Error,
                np.linalg.LinAlgError,
            ) as exc:
                pair = None
                warnings.append(f"gallery_guidance_unavailable:{exc}")
            # gallery 配对成功：补来源、换 route、重算残差，并把前面 route 留下的旧 warning 清掉喵。
            if pair is not None:
                candidates, _ = pair
                for track in candidates:
                    track.origins += ("spleeter:music_first_vocals",)
                route = "gallery_pair"
                overlap_residual_ratio = _signal_residual_ratio(
                    speech_vocal_scaled, candidates[0].audio + candidates[1].audio
                )
                unresolved_overlap = (
                    overlap_residual_ratio > _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO
                )
                # 只保留未分类时长和各模型的失败提示，其它旧提示已经不适用了。
                warnings = [
                    w
                    for w in warnings
                    if w.startswith("unclassified_vocal_activity_seconds=")
                    or w.partition(":")[0].endswith("_failed")
                ]
                if unresolved_overlap:
                    warnings.append("possible_unresolved_speech_in_background")
                ambiguous = sum(c.identity_ambiguous for c in candidates)
                if ambiguous:
                    warnings.append(f"ambiguous_speaker_identities:{ambiguous}")
                conservative_embedding_fallbacks = 0
        # 原有分组完成后再复核孤立的整条歌声轨，不干扰已分好的对白。
        # 转移的是已淡化的同一条音频，回混时只扣减一次。
        if (
            route == "turn_grouping"
            and observed_speech
            and not overlap_detected
            and not unresolved_overlap
            and not conservative_embedding_fallbacks
            and len(vocal_music_regions) == 1
            and not unclassified_regions
        ):
            region, start, end = vocal_music_regions[0]
            spoken = spoken_turn(
                self,
                region,
                (start, end),
                vocal_music_audio,
                accompaniment_scaled,
                mixture_frames,
                candidates,
            )
            if spoken is not None:
                candidates.append(spoken)
                candidates.sort(key=lambda item: item.start)
                speech_regions.append(
                    (
                        replace(region, kind="speech", confidence=spoken.confidence),
                        start,
                        end,
                    )
                )
                speech_regions.sort(key=lambda item: item[1])
                vocal_music_intervals = ()
                vocal_music_confidence = 0.0
        self._progress_update("speech", 0.70, "音乐优先分轨完成")
        # 残差 = 原 mixture 减掉全部 speech candidate，再减掉 vocal_music 段喵。
        residual = mixture_scaled.copy()
        for candidate in candidates:
            residual -= candidate.audio
        if vocal_music_intervals:
            residual -= vocal_music_audio
        residual = np.ascontiguousarray(residual, dtype=np.float32)
        # 把这一轮的结果打包成 state，留给后面的 overlap 重试和 stereo 路线用。
        self._music_first_state = _MusicFirstState(
            vocals_scaled=vocals_scaled,
            accompaniment_scaled=accompaniment_scaled,
            vocal_music_intervals=vocal_music_intervals,
            music_intervals=music_intervals,
            unclassified_intervals=unclassified_intervals,
            mixture_frames=mixture_frames,
            mixture_labels_valid=isinstance(analyzer, MusicGapAnalyzer)
            and analyzer.labels_valid,
            vocal_music_confidence=vocal_music_confidence,
            music_confidence=float(np.mean(strong_music_scores)),
            reconstruction_error=reconstruction_error,
            route=route,
            speech_turns=len(speech_regions),
            speech_intervals=tuple((s, e) for _, s, e in speech_regions),
            # 按实际用到的来源去重记录 background_models，voxlock 与 sepformer 只在出现时才算喵。
            background_models=tuple(
                dict.fromkeys(
                    (
                        "spleeter",
                        "audio-tagger",
                        *(
                            ("voxlock",)
                            if any(
                                "voxlock" in origin
                                for candidate in candidates
                                for origin in candidate.origins
                            )
                            else ()
                        ),
                        *(
                            ("sepformer-libri3mix",)
                            if any(
                                origin.startswith("sepformer:")
                                for candidate in candidates
                                for origin in candidate.origins
                            )
                            else ()
                        ),
                    )
                )
            ),
            overlap_residual_ratio=overlap_residual_ratio,
            unresolved_overlap=unresolved_overlap,
            conservative_embedding_fallbacks=conservative_embedding_fallbacks,
        )
        return candidates, residual, warnings
