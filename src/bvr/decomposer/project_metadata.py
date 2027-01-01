"""给渲染好的分解项目组装对外输出的 metadata 字典喵。"""

from __future__ import annotations

from ..timeline import Track, TrackKind
from . import single_vad
from .activity_evidence import ORIGIN as ACTIVITY_ORIGIN
from .context import _DecomposerContext
from .crowded_dialogue import ORIGIN as AUDITION_ORIGIN
from .echo_recovery import ORIGIN as ECHO_ORIGIN
from .four_dialogue import ORIGIN as FOUR_ORIGIN
from .fragment_groups import ORIGIN as FRAGMENT_ORIGIN
from .independent_speech import ORIGIN as CONSENSUS_ORIGIN
from .noise_reduction import ORIGIN as DENOISE_ORIGIN
from .prompted_speech import ORIGIN as PROMPTED_ORIGIN
from .reflected_dialogue import ORIGIN as REFLECTED_ORIGIN
from .remix_sources import ORIGIN as REMIX_ORIGIN
from .residual_triple import ORIGIN as RESIDUAL_ORIGIN
from .residual_windows import ORIGIN as PHRASE_ORIGIN
from .solo_turns import ORIGIN as SOLO_ORIGIN
from .stereo_recovery import STEREO_ORIGIN
from .subset_recovery import ORIGIN as SUBSET_ORIGIN
from .turn_export import ORIGIN as TURN_ORIGIN
from .types import _MusicFirstState, _SpeechCandidate
from .wideband_dialogue import ORIGIN as WIDEBAND_ORIGIN


class ProjectMetadataMixin(_DecomposerContext):
    """根据运行时真正参与协作的对象，拼出对外的 timeline metadata 喵。"""

    def _build_project_metadata(
        self,
        tracks: list[Track],
        candidates: list[_SpeechCandidate],
        music_first: _MusicFirstState | None,
        gain: float,
    ) -> dict[str, object]:
        """返回写进结果的 metadata 字典；`music_first` 为 None 时相关字段降级成空值喵。"""
        cfg = self.config
        # speaker_count_estimated 为真表示 num_speakers == -1，即说话人数由算法估计
        return {
            "analysis_sample_rate": self.sample_rate,
            "background_reduction_applied": any(
                DENOISE_ORIGIN in c.origins for c in candidates
            ),
            "max_speakers": cfg.max_speakers,
            "single": cfg.single,
            **(
                {
                    "remix_track_ids": [
                        t.track_id for t in tracks if t.kind != TrackKind.MASTER
                    ],
                    "remix_target": "mono_master_channel_mean",
                }
                if cfg.single == "remix"
                else {}
            ),
            "speaker_count_estimated": cfg.num_speakers == -1,
            "speakers_extracted": len(candidates),
            "soundtrack_residual_copies": list(music_first.soundtrack_residual_copies)
            if music_first
            else [],
            "soundtrack_returned_words": list(music_first.soundtrack_returned_words)
            if music_first
            else [],
            "soundtrack_completed_dialogue": list(
                music_first.soundtrack_completed_dialogue
            )
            if music_first
            else [],
            "soundtrack_faint_turns": list(music_first.soundtrack_faint_turns)
            if music_first
            else [],
            "soundtrack_singing_from_background": list(
                music_first.soundtrack_singing_from_background
            )
            if music_first
            else [],
            "soundtrack_singing_from_speech": list(
                music_first.soundtrack_singing_from_speech
            )
            if music_first
            else [],
            "soundtrack_sung_tails": list(music_first.soundtrack_sung_tails)
            if music_first
            else [],
            "soundtrack_partial_turns": list(music_first.soundtrack_partial_turns)
            if music_first
            else [],
            "soundtrack_background_turns": list(music_first.soundtrack_background_turns)
            if music_first
            else [],
            # 路由判定按固定优先级从高到低匹配：music_first 优先，其次看候选的 origins 里
            # 有没有更“强”的来源标记，最后兜底 conventional。
            "separation_route": (
                f"music_first:{music_first.route}"
                if music_first is not None
                else STEREO_ORIGIN
                if any(STEREO_ORIGIN in c.origins for c in candidates)
                else REFLECTED_ORIGIN
                if any(REFLECTED_ORIGIN in c.origins for c in candidates)
                else ECHO_ORIGIN
                if any(ECHO_ORIGIN in c.origins for c in candidates)
                else TURN_ORIGIN
                if any(TURN_ORIGIN in c.origins for c in candidates)
                else SUBSET_ORIGIN
                if any(SUBSET_ORIGIN in c.origins for c in candidates)
                else AUDITION_ORIGIN
                if any(AUDITION_ORIGIN in c.origins for c in candidates)
                else FOUR_ORIGIN
                if any(FOUR_ORIGIN in c.origins for c in candidates)
                else FRAGMENT_ORIGIN
                if any(FRAGMENT_ORIGIN in c.origins for c in candidates)
                else REMIX_ORIGIN
                if any(REMIX_ORIGIN in c.origins for c in candidates)
                else "mono:verified_speech_phrases"
                if any(PHRASE_ORIGIN in c.origins for c in candidates)
                else "mono:verified_residual_triple"
                if any(RESIDUAL_ORIGIN in c.origins for c in candidates)
                else "mono:verified_wideband"
                if any(WIDEBAND_ORIGIN in c.origins for c in candidates)
                else "mono:activity_checked"
                if any(ACTIVITY_ORIGIN in c.origins for c in candidates)
                else "mono:target_checked"
                if any(PROMPTED_ORIGIN in c.origins for c in candidates)
                else "mono:independent_speech"
                if any(CONSENSUS_ORIGIN in c.origins for c in candidates)
                else single_vad.ORIGIN
                if any(single_vad.ORIGIN in c.origins for c in candidates)
                else SOLO_ORIGIN
                if any(SOLO_ORIGIN in c.origins for c in candidates)
                else "gallery_guided"
                if any(
                    origin.startswith("sepformer:gallery_")
                    for c in candidates
                    for origin in c.origins
                )
                else "conventional"
            ),
            "music_first_reconstruction_error": (
                # 重建成 6 位小数就够了，太详细反而显得心虚喵
                round(music_first.reconstruction_error, 6)
                if music_first is not None
                else None
            ),
            "music_first_speech_turns": (
                music_first.speech_turns if music_first is not None else None
            ),
            "soundtrack_turn_intervals": list(music_first.soundtrack_turn_intervals)
            if music_first
            else [],
            "soundtrack_projection_intervals": list(
                music_first.soundtrack_projection_intervals
            )
            if music_first
            else [],
            "soundtrack_rejected_turns": music_first.soundtrack_rejected_turns
            if music_first
            else 0,
            "music_first_vocal_music_intervals": (
                [list(interval) for interval in music_first.vocal_music_intervals]
                if music_first is not None
                else []
            ),
            "music_first_unclassified_intervals": (
                [list(interval) for interval in music_first.unclassified_intervals]
                if music_first is not None
                else []
            ),
            "music_first_speaker_similarity": (
                cfg.music_first_speaker_similarity if music_first is not None else None
            ),
            "music_first_overlap_residual_ratio": (
                round(music_first.overlap_residual_ratio, 6)
                if music_first is not None
                and music_first.overlap_residual_ratio is not None
                else None
            ),
            # 只有真的存在 overlap 记录时才把这些字段展开进字典，空列表就不占位置
            **(
                {
                    "music_first_verified_overlap_intervals": list(
                        music_first.verified_overlap_intervals
                    ),
                    "music_first_spatial_overlap_intervals": list(
                        music_first.spatial_overlap_intervals
                    ),
                }
                if music_first and music_first.verified_overlap_intervals
                else {}
            ),
            # 把被搬走的 singing 区间也一起报出来，有才报，没有就算了
            **(
                {
                    "music_first_transferred_singing_intervals": list(
                        music_first.transferred_singing_intervals
                    )
                }
                if music_first and music_first.transferred_singing_intervals
                else {}
            ),
            "music_first_unresolved_overlap": (
                music_first.unresolved_overlap if music_first is not None else False
            ),
            "music_first_conservative_embedding_groups": (
                music_first.conservative_embedding_fallbacks
                if music_first is not None
                else 0
            ),
            "blind_speaker_separation_enabled": self._blind_separator is not None,
            "blind_speaker_separation_model": (
                "sepformer-libri3mix" if self._blind_separator is not None else None
            ),
            "continuous_sepformer_stems": cfg.continuous_sepformer_stems,
            "refine_crowded_speech": cfg.refine_crowded_speech,
            "cinematic_vocals": cfg.cinematic_vocals,
            "recover_dialogue_gaps": cfg.recover_dialogue_gaps,
            "background_separated": any(
                track.kind is TrackKind.BACKGROUND for track in tracks
            ),
            "normalization_gain": round(gain, 8),
            "diarization_enabled": self._diarizer is not None,
            "diarization_embedding": (
                cfg.diarization_embedding if self._diarizer is not None else None
            ),
            "diarization_cluster_threshold": (
                cfg.cluster_threshold if self._diarizer is not None else None
            ),
            "speaker_count_mode": (
                cfg.speaker_count_mode if self._diarizer is not None else None
            ),
            "min_speaker_eigengap": (
                cfg.min_speaker_eigengap if self._diarizer is not None else None
            ),
            "diarization_boundary_padding_seconds": (
                cfg.diarization_boundary_padding_seconds
                if self._diarizer is not None
                else None
            ),
            "extraction_consistency_enabled": cfg.enforce_extraction_consistency,
            "crosstalk_gating_enabled": cfg.enable_crosstalk_gating,
            # 所有候选累计被 crosstalk gating 压掉的秒数，保留 3 位小数
            "crosstalk_gated_seconds": round(
                sum(candidate.crosstalk_gated_seconds for candidate in candidates),
                3,
            ),
            "voiceprint_model": cfg.voiceprint_model,
            "gallery_guided_requested": cfg.gallery_guided,
            "gallery_recursive_separation": any(
                # 这三个 origin 都算递归式 gallery 分离；命中任一即可
                origin
                in (
                    "sepformer:gallery_recursive",
                    "sepformer:gallery_rate_recursive",
                    "sepformer:gallery_anchor_group",
                )
                for c in candidates
                for origin in c.origins
            ),
            "gallery_local_reference": any(
                "gallery:local_reference" in c.origins for c in candidates
            ),
            "gallery_model": self._identity_config.embedding_model
            if self._gallery is not None
            else None,
        }
