"""把 speech 候选渲染成时间线 track，并生成归属解析诊断喵。"""

from __future__ import annotations

import numpy as np

from ..audio import (
    normalize_level,
)
from ..separation.variable_count import MODEL_ID as VARIABLE_MODEL_ID
from ..timeline import (
    RenderMode,
    TimelineClip,
    TrackKind,
)
from ..types import SemanticAssessment
from . import single_vad
from .activity_edges import ORIGIN as EDGE_ORIGIN
from .activity_evidence import ORIGIN as ACTIVITY_ORIGIN
from .context import _DecomposerContext
from .continuous_music import ORIGIN as CONTINUOUS_MUSIC_ORIGIN
from .crowded_dialogue import ORIGIN as AUDITION_ORIGIN
from .echo_recovery import ORIGIN as ECHO_ORIGIN
from .four_dialogue import ORIGIN as FOUR_ORIGIN
from .fragment_groups import ORIGIN as FRAGMENT_ORIGIN
from .independent_speech import ORIGIN as CONSENSUS_ORIGIN
from .mixed_coverage import PAIR_CHECKED
from .music_overlap_evidence import MUSIC_PAIR_ORIGIN
from .noise_reduction import ORIGIN as DENOISE_ORIGIN
from .overlap_complement import WEAK_ORIGIN
from .pair_refresh import PAIR_ORIGIN
from .partial_music import ORIGIN as PARTIAL_ORIGIN
from .program_speakers import ORIGIN as PROGRAM_ORIGIN
from .prompted_speech import ORIGIN as PROMPTED_ORIGIN
from .reflected_dialogue import ORIGIN as REFLECTED_ORIGIN
from .remix_sources import ORIGIN as REMIX_ORIGIN
from .residual_triple import ORIGIN as RESIDUAL_ORIGIN
from .residual_windows import ORIGIN as PHRASE_ORIGIN
from .solo_turns import ECHO_TURN_ORIGIN
from .solo_turns import ORIGIN as SOLO_ORIGIN
from .soundtrack_provenance import transfer_models
from .spoken_music import ORIGIN as SPOKEN_TURN_ORIGIN
from .stereo_recovery import STEREO_ORIGIN
from .subset_recovery import ORIGIN as SUBSET_ORIGIN
from .turn_export import ORIGIN as TURN_ORIGIN
from .types import (
    _RenderedTrack,
    _SpeechCandidate,
)
from .vocal_bus import ORIGIN as VOCAL_BUS_ORIGIN
from .wideband_dialogue import ORIGIN as WIDEBAND_ORIGIN


def _stem_metadata(origins: tuple[str, ...]) -> tuple[RenderMode, bool]:
    """分离标记与末端复核资格，供实时导出和离线重放共用。"""
    if any(
        item in (DENOISE_ORIGIN, STEREO_ORIGIN, ECHO_ORIGIN, VARIABLE_MODEL_ID, TURN_ORIGIN)
        or "voxlock" in item
        or item.startswith(("sepformer:", "spleeter:"))
        for item in origins
    ):
        return RenderMode.SEPARATED_STEM, True
    if FOUR_ORIGIN in origins:
        # 四人路线已做两两活动与身份核验，保持原有的末端复核决策。
        return RenderMode.SEPARATED_STEM, False
    # 区间切片由 render_mode 排除。重放缺来源的旧 stem 时保留默认资格。
    return RenderMode.REGION_SLICE, True


class SpeechRenderingMixin(_DecomposerContext):
    """负责 speech 候选到时间线 track 的渲染以及归属解析诊断。"""

    def _has_unresolved_speech(self, residual: np.ndarray) -> bool:
        """判断残差里是否还藏着够长、且语义上确实是语音的内容。"""
        if len(residual) == 0:
            return False
        normalized = normalize_level(
            residual,
            target_rms_dbfs=self._engine_config.target_rms_dbfs,
            peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
        )
        segments = self._segmenter.segments(normalized, self.sample_rate)
        # 至少要凑够 `min_speaker_track_seconds` 的语音量。
        required = int(self.config.min_speaker_track_seconds * self.sample_rate)
        excerpts = []
        # 最多从各 VAD 段里累计截取 5 秒音频送语义评估，省算力。
        remaining = int(5.0 * self.sample_rate)
        for segment in segments:
            take = min(remaining, segment.end_sample - segment.start_sample)
            if take > 0:
                excerpts.append(
                    normalized[segment.start_sample : segment.start_sample + take]
                )
                remaining -= take
            if remaining <= 0:
                break
        if not excerpts or sum(len(item) for item in excerpts) < required:
            return False
        combined = np.concatenate(excerpts)
        # 没有语义模型时只能信 VAD 的结果。
        if self._semantic is None:
            return True
        assessment = self._semantic.assess(combined, self.sample_rate)
        # 语音概率要过阈值，且不低于干扰（音乐等）概率才算未解决语音。
        return bool(
            assessment != SemanticAssessment()
            and assessment.speech_probability >= self.config.semantic_speech_threshold
            and assessment.speech_probability >= assessment.interference_probability
        )

    def _speech_rendered_tracks(
        self,
        candidates: list[_SpeechCandidate],
        gain: float,
        duration: float,
    ) -> list[_RenderedTrack]:
        """把候选列表转成 `_RenderedTrack`，分配唯一 track id 并汇总 notes 与模型来源。"""
        rendered: list[_RenderedTrack] = []
        unknown_number = 0
        used_ids: set[str] = set()
        for candidate in candidates:
            # 已识别说话人用 `speech.<speaker_id>`；匿名说话人按出现顺序编号 speaker_01...
            if candidate.speaker_id:
                base_id = f"speech.{candidate.speaker_id}"
                label = f"Speech · {candidate.display_name or candidate.speaker_id}"
                kind = TrackKind.SPEECH
                track_speaker = candidate.speaker_id
                display_name = candidate.display_name
            else:
                unknown_number += 1
                base_id = f"speech.speaker_{unknown_number:02d}"
                label = f"Speaker {unknown_number:02d}"
                kind = TrackKind.SPEECH
                track_speaker = None
                display_name = None
            # 重名时依次加 `.2`、`.3` 后缀，保证 track id 全局唯一。
            track_id = base_id
            suffix = 2
            while track_id in used_ids:
                track_id = f"{base_id}.{suffix}"
                suffix += 1
            used_ids.add(track_id)
            # clip 时间转毫秒并夹在 [0, duration] 内；标签区分已知与匿名说话人。
            clips = tuple(
                TimelineClip(
                    start_ms=max(0, round(start * 1000)),
                    end_ms=min(round(duration * 1000), round(end * 1000)),
                    labels=(
                        "speech",
                        "known_speaker" if candidate.speaker_id else "unknown_speaker",
                    ),
                    confidence=float(confidence),
                )
                for start, end, confidence in candidate.clips
            )
            # notes 记录可追溯的解析信息：来源标签、聚簇编号、串扰门控秒数等。
            notes = [f"origin={','.join(candidate.origins)}"]
            if candidate.cluster_id is not None:
                notes.append(f"speaker_cluster={candidate.cluster_id}")
            if candidate.cluster_similarity is not None:
                notes.append(f"cluster_similarity={candidate.cluster_similarity:.3f}")
            if candidate.competitor_similarity is not None:
                notes.append(
                    f"competitor_similarity={candidate.competitor_similarity:.3f}"
                )
            if candidate.crosstalk_gated_seconds > 0.0:
                notes.append(
                    f"crosstalk_gated_seconds={candidate.crosstalk_gated_seconds:.3f}"
                )
            if candidate.identity_ambiguous:
                notes.append("identity withheld: ambiguous gallery assignment")
            if "recurrent_voice_split" in candidate.origins:
                notes.append(
                    "recurring voices assigned by time within the extracted stem; any gating time precedes the split"
                )
            if "accompaniment_projection" in candidate.origins:
                notes.append("per-turn fitted accompaniment projection removed")
            if "embedding_unavailable_conservative_group" in candidate.origins:
                notes.append(
                    "turn embedding unavailable; grouped conservatively to avoid extra speakers"
                )
            if EDGE_ORIGIN in candidate.origins:
                notes.append("verified speech restored at a crop boundary")
            if VOCAL_BUS_ORIGIN in candidate.origins:
                notes.append(
                    "speaker checked on the mixture and after subtracting the retained accompaniment"
                )
            if STEREO_ORIGIN in candidate.origins:
                notes.append(
                    "two independent overlapping voices verified at distinct stereo positions"
                )
            elif REFLECTED_ORIGIN in candidate.origins:
                notes.append(
                    "speech recovered from the accompaniment estimate after echo and identity checks"
                )
            elif ECHO_ORIGIN in candidate.origins:
                notes.append(
                    "direct speech checked separately; verified reflections rendered with its speaker"
                )
            elif PROGRAM_ORIGIN in candidate.origins:
                notes.append("speech separated on a verified spatial dialogue channel")
            elif PHRASE_ORIGIN in candidate.origins:
                notes.append("verified voices matched across pauses in the mixture")
            elif RESIDUAL_ORIGIN in candidate.origins:
                notes.append(
                    "three voices checked in the original mixture and after removing one speaker"
                )
            elif TURN_ORIGIN in candidate.origins:
                notes.append(
                    "separated overlap verified against independent solo turns, two model outputs and isolated pairs"
                )
            elif SUBSET_ORIGIN in candidate.origins:
                notes.append(
                    "verified concurrent speakers against estimates of individual participants and their subsets"
                )
            elif AUDITION_ORIGIN in candidate.origins:
                notes.append(
                    "every pair followed the same two isolated voice cues on unheard speech in both directions"
                )
            elif FOUR_ORIGIN in candidate.origins:
                notes.append(
                    "four speech images verified after withholding each speaker in turn"
                )
            elif FRAGMENT_ORIGIN in candidate.origins:
                notes.append(
                    "fragment ownership, local activity and cross-fragment identity checked"
                )
            elif REMIX_ORIGIN in candidate.origins:
                notes.append(
                    "fragment sum checked against independent separators and level changes"
                )
            elif ACTIVITY_ORIGIN in candidate.origins:
                notes.append(
                    "overlap in the mixture resolved into independently checked single-voice stems"
                )
            elif PROMPTED_ORIGIN in candidate.origins:
                notes.append(
                    "target extraction checked on speech outside each enrollment excerpt"
                )
            elif CONSENSUS_ORIGIN in candidate.origins:
                notes.append(
                    "speech image corroborated across shifted separator inputs"
                )
            elif PARTIAL_ORIGIN in candidate.origins:
                notes.append(
                    "two primary voices recovered over music. Other speech may remain mixed"
                )
            elif CONTINUOUS_MUSIC_ORIGIN in candidate.origins:
                notes.append(
                    "simultaneous speech and accompaniment verified across the full recording"
                )
            elif MUSIC_PAIR_ORIGIN in candidate.origins:
                notes.append(
                    "speech images recovered inside verified music-backed overlap intervals; other turns retained"
                )
            elif ECHO_TURN_ORIGIN in candidate.origins:
                notes.append(
                    "original turns retained after speaker and overlap checks on de-reverberated speech"
                )
            elif candidate.audio is not None:
                music_first_origin = any(
                    item.startswith("spleeter:") for item in candidate.origins
                )
                notes.append(
                    "music-first vocal stem; target-speaker isolated"
                    if music_first_origin
                    and any("voxlock" in item for item in candidate.origins)
                    else "music-first vocal stem; overlap separated"
                    if music_first_origin
                    and any(item.startswith("sepformer:") for item in candidate.origins)
                    else "music-first vocal stem grouped by turn embedding"
                    if music_first_origin
                    else "target-speaker isolated"
                    if any("voxlock" in item for item in candidate.origins)
                    else "blind source separated"
                    if any(item.startswith("sepformer:") for item in candidate.origins)
                    else "region slice"
                )
            # 先按来源标签汇总转移模型，再按特殊路线追加对应的 VAD/分离/提取模型。
            models: list[str] = transfer_models(candidate.origins, self.config)
            if PAIR_ORIGIN in candidate.origins:
                models.extend(
                    (
                        "convtasnet-libri2mix-16k",
                        "convtasnet-libri3mix-16k",
                        "pyannote-segmentation-3.0",
                    )
                )
            if VARIABLE_MODEL_ID in candidate.origins:
                models.extend((VARIABLE_MODEL_ID, "spleeter"))
            # `guide:` 前缀只是标记引导来源，不参与模型名匹配。
            model_origins = [o.removeprefix("guide:") for o in candidate.origins]
            if (
                STEREO_ORIGIN in candidate.origins
                or CONSENSUS_ORIGIN in candidate.origins
            ):
                models.extend(("silero-vad", "audio-tagger"))
            if (
                EDGE_ORIGIN in candidate.origins
                or PHRASE_ORIGIN in candidate.origins
                or RESIDUAL_ORIGIN in candidate.origins
                or ACTIVITY_ORIGIN in candidate.origins
                or FRAGMENT_ORIGIN in candidate.origins
                or REMIX_ORIGIN in candidate.origins
            ):
                models.extend(
                    ("silero-vad", "audio-tagger", "pyannote-segmentation-3.0")
                )
            if (
                AUDITION_ORIGIN in candidate.origins
                or PAIR_CHECKED in candidate.origins
                or SUBSET_ORIGIN in candidate.origins
                or TURN_ORIGIN in candidate.origins
            ):
                models.append("convtasnet-libri2mix-16k")
            if any(
                o in candidate.origins
                for o in (FOUR_ORIGIN, AUDITION_ORIGIN, SUBSET_ORIGIN, TURN_ORIGIN)
            ):
                models.extend(
                    (
                        "silero-vad",
                        "audio-tagger",
                        "pyannote-segmentation-3.0",
                        "sepformer-libri3mix",
                    )
                )
                if TURN_ORIGIN not in candidate.origins or len(candidates) == 3:
                    models.append("convtasnet-libri3mix-16k")
            if PROMPTED_ORIGIN in candidate.origins:
                models.extend(("silero-vad", "audio-tagger", "voxlock"))
            if WEAK_ORIGIN in candidate.origins:
                notes.append(
                    "overlap supported by shifted speech estimates, independent wideband speech and diarization"
                )
                models.extend(("pyannote-segmentation-3.0", "convtasnet-libri3mix-16k"))
            if (
                WIDEBAND_ORIGIN in candidate.origins
                or REMIX_ORIGIN in candidate.origins
            ):
                models.append("convtasnet-libri3mix-16k")
            if ECHO_ORIGIN in candidate.origins:
                models.extend(("silero-vad", "audio-tagger", "sepformer-libri3mix"))
            if PROGRAM_ORIGIN in candidate.origins:
                models.extend(("silero-vad", "audio-tagger", "spleeter"))
            if DENOISE_ORIGIN in candidate.origins:
                models.append("gtcrn")
            if ECHO_TURN_ORIGIN in candidate.origins:
                models.append("sepformer-libri3mix")
            if single_vad.ORIGIN in candidate.origins:
                models.append("silero-vad")
                notes.append("single speaker specified by caller, overlapping voices remain mixed")
            if SOLO_ORIGIN in candidate.origins:
                models.extend(
                    (
                        "silero-vad",
                        "pyannote-segmentation-3.0",
                        "eres2net_base",
                        "wespeaker_en_r34_lm",
                    )
                )
                if self._semantic is not None:
                    models.append("audio-tagger")
            elif any(item.startswith("diarization:") for item in model_origins):
                models.extend(
                    ("pyannote-segmentation-3.0", self.config.diarization_embedding)
                )
            if (
                CONTINUOUS_MUSIC_ORIGIN in candidate.origins
                or REFLECTED_ORIGIN in candidate.origins
                or PARTIAL_ORIGIN in candidate.origins
            ):
                models.extend(
                    (
                        "silero-vad",
                        "audio-tagger",
                        "pyannote-segmentation-3.0",
                        "spleeter",
                        "convtasnet-libri2mix-16k"
                        if REFLECTED_ORIGIN in candidate.origins
                        else "convtasnet-libri3mix-16k",
                        "eres2net_base",
                        "wespeaker_en_r34_lm",
                    )
                )
            if SPOKEN_TURN_ORIGIN in candidate.origins:
                models.extend(
                    (
                        "audio-tagger",
                        "silero-vad",
                        "pyannote-segmentation-3.0",
                        "eres2net_base",
                        "wespeaker_en_r34_lm",
                    )
                )
                notes.append(
                    "isolated spoken turn confirmed on the vocal stem and accompaniment"
                )
            if any("voxlock" in item for item in model_origins):
                models.append("voxlock")
            if any(item.startswith("sepformer:") for item in model_origins):
                models.append("sepformer-libri3mix")
            if any(item.startswith("spleeter:") for item in model_origins):
                models.extend(("spleeter", "audio-tagger"))
            # 候选分析无论走哪条路线都会抽声纹，用于一致性、去重和可选的声纹库身份映射。
            models.append(self.config.voiceprint_model)
            if candidate.identity_model is not None:
                models.append(candidate.identity_model)
            mode, eligible = _stem_metadata(candidate.origins)
            # 音频先除掉整体 `gain` 恢复原始电平，再以连续 float32 数组写入 track。
            rendered.append(
                _RenderedTrack(
                    track_id=track_id,
                    kind=kind,
                    label=label,
                    audio=np.ascontiguousarray(
                        candidate.audio / gain, dtype=np.float32
                    ),
                    render_mode=mode,
                    identity_review_eligible=eligible,
                    clips=clips,
                    confidence=candidate.confidence,
                    speaker_id=track_speaker,
                    display_name=display_name,
                    identity_score=candidate.identity_score,
                    models=tuple(dict.fromkeys(models)),
                    notes=tuple(notes),
                )
            )
        return rendered
