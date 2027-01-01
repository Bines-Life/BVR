"""残差背景的分类、音乐/人声分离与轨道渲染喵。"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Iterator, Sequence

import numpy as np

from ..audio import (
    _resample,
    rms_dbfs,
)
from ..errors import AudioLoadError, ModelError
from ..progress import ProgressTracker
from ..soundscape import (
    EventRegion,
    SoundscapeAnalyzer,
    SoundscapeFrame,
)
from ..timeline import (
    RenderMode,
    TimelineClip,
    TrackKind,
    merge_intervals,
)
from .audio_ops import (
    _active_rms_dbfs,
    _fade_regions,
)
from .background_evidence import supported_regions
from .context import _DecomposerContext
from .music_gap_warning import MusicGapAnalyzer, missed_dialogue
from .types import (
    _RenderedTrack,
)

SPEECH_IN_BACKGROUND = "possible_unresolved_speech_in_background"


def _has_background_speech(
    frames: Iterable[SoundscapeFrame],
    samples: np.ndarray,
    rate: int,
    gain: float,
    min_seconds: float,
    *,
    dc: float = 0.0,
) -> bool:
    """按原始电平累计不重叠的时间格。只还原当前格，避免逐帧复制整段。"""
    # 分散时间格的浮点秒差相加会在 1.5 秒边缘漏掉一个判定。
    evidence_samples = 0
    safe_gain = gain if gain > 1e-12 else 1.0
    for frame in frames:
        if not (
            0.65 <= frame.speech_probability <= 1.0
            and frame.speech_probability > frame.confidence + 0.10
        ):
            continue
        first = max(0, round(frame.start * rate))
        last = min(len(samples), round(frame.end * rate))
        if last <= first:
            continue
        block = samples[first:last]
        if dc:
            block = np.subtract(block, dc, dtype=np.float32)
        level = rms_dbfs(block if safe_gain == 1.0 else block / safe_gain)
        if level is not None and level >= -55.0:
            evidence_samples += last - first
            if evidence_samples / rate >= max(1.5, min_seconds):
                return True
    return False


class BackgroundRenderingMixin(_DecomposerContext):
    """负责残差背景分类、音乐/人声分离以及生成各条背景轨道的混入类喵。"""

    def _export_has_speech(
        self, audio: np.ndarray, source_rate: int, gain: float, dc: float
    ) -> bool:
        """仅诊断最终母带减去已导出人声后的背景，绝不修改写盘波形。"""
        cfg = self.config
        minimum = cfg.min_speaker_track_seconds
        if self._semantic is None or len(audio) / source_rate < max(1.5, minimum):
            return False
        self._progress_update("write", None, "正在复核导出背景中的语音")
        try:
            aligned = _resample(audio, source_rate, self.sample_rate)
        except AudioLoadError:
            logging.getLogger(__name__).warning("背景语音复核重采样失败", exc_info=True)
            return False
        # 原电平峰值已低于告警的 RMS 门槛时，不再调用标签模型。
        peak = max(abs(float(aligned.min()) - dc), abs(float(aligned.max()) - dc))
        if not np.isfinite(peak) or peak < 10 ** (-55.0 / 20):
            return False
        analyzer = SoundscapeAnalyzer(
            self._semantic,
            window_seconds=cfg.event_window_seconds,
            hop_seconds=cfg.event_hop_seconds,
            confidence_threshold=cfg.event_threshold,
        )

        def frames() -> Iterator[SoundscapeFrame]:
            stream = analyzer._iter_frames(
                aligned, self.sample_rate, normalization=(dc, gain)
            )
            index = 0
            last_update = 0.0
            while True:
                try:
                    frame = next(stream, None)
                except (
                    ModelError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    TypeError,
                    OverflowError,
                    AttributeError,
                ):
                    logging.getLogger(__name__).warning(
                        "背景语音复核失败", exc_info=True
                    )
                    return
                if frame is None:
                    return
                # 不同窗使用不同的进度消息，避免去重吞掉长任务的取消检查。
                # 回调可取消工程或抛出异常，不能被可选的标签检查捕获。
                index += 1
                now = time.monotonic()
                if (
                    index == 1
                    or now - last_update >= ProgressTracker.MIN_INTERVAL_SECONDS
                ):
                    self._progress_update(
                        "write", None, f"正在复核导出背景中的语音（第 {index} 窗）"
                    )
                    last_update = now
                yield frame

        return _has_background_speech(
            frames(), aligned, self.sample_rate, 1.0, minimum, dc=dc
        )

    def _background_tracks(
        self,
        residual_scaled: np.ndarray,
        mixture_scaled: np.ndarray,
        gain: float,
        duration: float,
        *,
        reconstruction_dc: float | None = None,
        speech_tracks: Sequence[_RenderedTrack] = (),
    ) -> tuple[list[_RenderedTrack], list[str]]:
        """根据残差和语义帧生成背景、音乐、动物、环境等轨道，返回轨道列表与告警喵。"""
        cfg = self.config
        warnings: list[str] = []
        music_first = (
            getattr(self, "_music_first_state", None)
            if cfg.enable_music_separation
            else None
        )
        residual_level = rms_dbfs(residual_scaled)
        # 残差电平低于 -55 dBFS 基本就是底噪，不算真的有背景
        has_background = residual_level is not None and residual_level >= -55.0
        if not has_background and music_first is None and reconstruction_dc is None:
            return [], warnings
        rendered: list[_RenderedTrack] = []
        # 把缩放过的残差还原回原始电平，方便让 gain 在渲染时统一再乘一次
        background_original = np.ascontiguousarray(
            residual_scaled / gain, dtype=np.float32
        )
        if reconstruction_dc is not None:
            background_original += reconstruction_dc
            # 独立重建的语音总线可能留下安静但可测量的残余。这里保留它用于
            # 加性回放，又不会把几乎静音的信号硬分类成另一种声音事件
            if not has_background and music_first is None:
                if np.linalg.norm(background_original) * gain > 1e-4 * np.linalg.norm(
                    mixture_scaled
                ):
                    rendered.append(
                        _RenderedTrack(
                            track_id="background",
                            kind=TrackKind.BACKGROUND,
                            label="Background residual after speech extraction",
                            audio=background_original,
                            render_mode=RenderMode.RESIDUAL_MIX,
                            clips=(
                                TimelineClip(
                                    0, round(duration * 1000), labels=("background",)
                                ),
                            ),
                            notes=("quiet reconstruction remainder",),
                        )
                    )
                return rendered, warnings
        frames: list[SoundscapeFrame] = []
        mixture_frames: list[SoundscapeFrame] = []
        regions: list[EventRegion] = []
        music_regions: list[EventRegion] = []
        residual_labels_valid = False
        self._progress_update("background", 0.05, "正在分析背景成分")

        def frame_progress(low: float, high: float):
            """生成把语义帧扫描进度映射到指定区间的回调喵。"""

            def report(done: int, total: int) -> None:
                self._progress_update(
                    "background",
                    low + (high - low) * done / max(1, total),
                    f"分析背景帧 {done}/{total}",
                )

            return report

        if self._semantic is not None:
            analyzer_type = (
                MusicGapAnalyzer
                if music_first is not None
                and cfg.single == "all"
                and speech_tracks
                and music_first.route == "turn_grouping"
                and music_first.mixture_labels_valid
                else SoundscapeAnalyzer
            )
            analyzer = analyzer_type(
                self._semantic,
                window_seconds=cfg.event_window_seconds,
                hop_seconds=cfg.event_hop_seconds,
                confidence_threshold=cfg.event_threshold,
            )
            # music-first 路线已经算过混音帧，直接复用，省一次推理
            if music_first is not None:
                mixture_frames = list(music_first.mixture_frames)
            else:
                analyzer.progress = frame_progress(0.05, 0.18)
                mixture_frames = analyzer.frames(mixture_scaled, self.sample_rate)
            analyzer.progress = frame_progress(0.18, 0.42)
            frames = (
                analyzer.frames(residual_scaled, self.sample_rate)
                if has_background
                else []
            )
            residual_labels_valid = (
                isinstance(analyzer, MusicGapAnalyzer) and analyzer.labels_valid
            )
            # 残差事件的置信度门限比原混音放松一些，但下限保底 0.20
            threshold = max(0.20, cfg.event_threshold * 0.8)
            regions = supported_regions(frames, mixture_frames, threshold)
            if (
                music_first is not None
                and music_first.accompaniment_reference_residual is not None
            ):
                reference = music_first.accompaniment_reference_residual
                level = rms_dbfs(reference)
                analyzer.progress = frame_progress(0.42, 0.48)
                earlier = (
                    analyzer.frames(reference, self.sample_rate)
                    if level is not None and level >= -55.0
                    else []
                )
                music_regions = supported_regions(earlier, mixture_frames, threshold)
            else:
                music_regions = regions
        self._progress_update("background", 0.50, "正在整理背景区域")
        full_duration_ms = round(duration * 1000)
        # 有分类区域就按区域切 clip，没有就退化成覆盖全长的 background clip
        background_clips = (
            tuple(
                TimelineClip(
                    start_ms=max(0, round(region.start * 1000)),
                    end_ms=min(full_duration_ms, round(region.end * 1000)),
                    labels=(region.family, *[label for label, _ in region.events[:2]]),
                    confidence=region.confidence,
                )
                for region in regions
            )
            if regions
            else (
                TimelineClip(
                    0, full_duration_ms, labels=("background",), confidence=1.0
                ),
            )
        )
        # 音乐轨是平行视图；即便只是已核验对话留下的低电平铺底，
        # 也必须在加性背景总和中出现一次
        keep_quiet_bed = (
            music_first is not None
            and music_first.route
            in ("verified_vocal_dialogue", "verified_crowded_dialogue")
            and reconstruction_dc is not None
            and np.linalg.norm(background_original) * gain
            > 1e-4 * np.linalg.norm(mixture_scaled)
        )
        if has_background or keep_quiet_bed:
            # 常规背景是母带与前景之差，提取模型由实际使用它的语音轨记录。
            background_models = music_first.background_models if music_first else ()
            background_notes = (
                (
                    (
                        "music-first residual: master minus speech tracks and vocal music; "
                        "fitted accompaniment remains intentionally"
                    ),
                )
                if music_first is not None
                else (
                    "residual mixture; may contain overlapping unseparated background sources",
                )
            )
            rendered.append(
                _RenderedTrack(
                    track_id="background",
                    kind=TrackKind.BACKGROUND,
                    label="Background residual after speech extraction",
                    audio=background_original,
                    render_mode=RenderMode.RESIDUAL_MIX,
                    clips=background_clips,
                    confidence=1.0,
                    models=background_models,
                    notes=background_notes,
                )
            )

        def intervals_for(*families: str, source=regions) -> list[tuple[float, float]]:
            """筛出指定类别且时长达到阈值的区域时间区间喵。"""
            return [
                (region.start, region.end)
                for region in source
                if region.family in families
                and region.duration >= cfg.min_event_track_seconds
            ]

        def region_conf(families: set[str], source=regions) -> float:
            """取指定类别中够长区域的平均置信度，没有则返回 0.0 喵。"""
            values = [
                region.confidence
                for region in source
                if region.family in families
                and region.duration >= cfg.min_event_track_seconds
            ]
            return float(sum(values) / len(values)) if values else 0.0

        def labels_for(families: set[str], source=regions) -> tuple[str, ...]:
            """按出现顺序去重收集区域事件标签，最多保留 5 个喵。"""
            values: list[str] = []
            for region in source:
                if region.family in families:
                    values.extend(label for label, _ in region.events[:2])
            return tuple(dict.fromkeys(values))[:5]

        music_intervals = intervals_for("music", "singing", source=music_regions)
        if music_first is not None:
            # 合并语义区域与 music-first 给出的音乐区间，缝隙不超过一个 hop
            music_intervals = merge_intervals(
                [*music_intervals, *music_first.music_intervals],
                max_gap_seconds=max(0.0, cfg.event_hop_seconds),
            )
        singing_intervals = (
            list(music_first.vocal_music_intervals)
            if music_first is not None
            else intervals_for("singing")
        )
        # 只有成功分离的波形能用作音乐轨。尤其不能以整段残差冒充歌声，
        # 否则写盘时会把对应时段的所有背景声一起从背景轨里扣掉。
        vocals_scaled = accompaniment_scaled = None
        need_accompaniment = cfg.single != "vocal" and bool(music_intervals)
        if music_first is not None:
            vocals_scaled = music_first.vocals_scaled
            if need_accompaniment:
                accompaniment_scaled = music_first.accompaniment_scaled
        elif cfg.enable_music_separation and (need_accompaniment or singing_intervals):
            self._progress_update("background", None, "正在分离背景中的音乐")
            try:
                if self._music is None:
                    raise ModelError("缺少 Spleeter 模型")
                if need_accompaniment:
                    _, accompaniment_scaled = self._music.separate(
                        mixture_scaled, self.sample_rate
                    )
                if singing_intervals:
                    vocals_scaled, _ = self._music.separate(
                        residual_scaled, self.sample_rate
                    )
            except (ModelError, OSError, RuntimeError, ValueError) as exc:
                vocals_scaled = accompaniment_scaled = None
                warnings.append(f"music_separation_failed:{type(exc).__name__}")
            else:
                self._progress_update("background", 0.82, "背景音乐分离完成")

        def make_track(
            track_id: str,
            kind: TrackKind,
            label: str,
            intervals: list[tuple[float, float]],
            source_scaled: np.ndarray,
            families: set[str],
            models: tuple[str, ...],
            notes: tuple[str, ...] = (),
            *,
            render_mode: RenderMode = RenderMode.SEPARATED_STEM,
            label_names: tuple[str, ...] | None = None,
            confidence_override: float | None = None,
        ) -> None:
            """按给定区间遮罩出一个轨道并追加到 `rendered`，能量太低时直接跳过喵。"""
            if not intervals:
                return
            merged = merge_intervals(intervals)
            # music-first 路线已渲染好的人声轨优先复用，避免二次淡入淡出
            if (
                track_id == "music.vocals"
                and music_first is not None
                and music_first.singing_rendered is not None
            ):
                masked_scaled = music_first.singing_rendered
            else:
                masked_scaled = _fade_regions(
                    source_scaled, self.sample_rate, merged, fade_ms=cfg.fade_ms
                )
            masked_level = _active_rms_dbfs(
                masked_scaled,
                self.sample_rate,
                merged,
            )
            keep_subtracted_vocal_music = (
                music_first is not None and track_id == "music.vocals"
            )
            # -52 dBFS 以下当作空轨丢掉；但已从背景里减掉的人声轨例外要保留
            if (
                masked_level is None or masked_level < -52.0
            ) and not keep_subtracted_vocal_music:
                return
            track_confidence = (
                confidence_override
                if confidence_override is not None
                else region_conf(families)
            )
            clips = tuple(
                TimelineClip(
                    start_ms=max(0, round(start * 1000)),
                    end_ms=min(full_duration_ms, round(end * 1000)),
                    labels=(
                        track_id,
                        *(
                            label_names
                            if label_names is not None
                            else labels_for(families)
                        ),
                    ),
                    confidence=track_confidence,
                )
                for start, end in merged
            )
            rendered.append(
                _RenderedTrack(
                    track_id=track_id,
                    kind=kind,
                    label=label,
                    audio=np.ascontiguousarray(masked_scaled / gain, dtype=np.float32),
                    render_mode=render_mode,
                    clips=clips,
                    confidence=track_confidence,
                    models=models,
                    notes=notes,
                )
            )

        self._progress_update("background", 0.90, "正在生成背景与事件轨")
        if accompaniment_scaled is not None:
            music_models: tuple[str, ...] = ("audio-tagger", "spleeter")
            if music_first is not None and music_first.verified_overlap_intervals:
                music_models = (*music_models, "sepformer-libri3mix")
                music_note = "accompaniment refined in verified dialogue intervals; parallel view outside the reconstruction sum"
            elif music_first and music_first.route.startswith("stereo_dialogue_over_"):
                music_note = "accompaniment estimated from the isolated music channel; parallel view outside the reconstruction sum"
            elif music_first is not None:
                music_note = "music-first fitted Spleeter accompaniment; parallel view outside the reconstruction sum"
            else:
                music_note = "Spleeter accompaniment masked to music regions"
            music_confidence = region_conf({"music", "singing"}, source=music_regions)
            if music_first is not None and music_confidence <= 0.0:
                music_confidence = music_first.music_confidence
            make_track(
                "music",
                TrackKind.MUSIC,
                "Music accompaniment",
                music_intervals,
                accompaniment_scaled,
                {"music", "singing"},
                music_models,
                (music_note,),
                label_names=labels_for({"music", "singing"}, source=music_regions),
                confidence_override=music_confidence,
            )
        if vocals_scaled is not None:
            vocal_models: tuple[str, ...] = ("audio-tagger", "spleeter")
            if music_first and music_first.soundtrack_role_models:
                vocal_models = music_first.soundtrack_role_models
            elif music_first and music_first.transferred_singing_intervals:
                vocal_models = music_first.background_models
            if music_first and music_first.soundtrack_turn_intervals:
                vocal_note = (
                    "local speech/singing role checked on the exported waveforms"
                )
            elif music_first and music_first.transferred_singing_intervals:
                vocal_note = "corroborated singing transferred from separated speech; excluded from background"
            elif music_first is not None:
                vocal_note = "music-first Spleeter vocal stem classified as singing; subtracted from background"
            else:
                vocal_note = "Spleeter vocal stem masked to singing regions"
            make_track(
                "music.vocals",
                TrackKind.MUSIC_VOCALS,
                "Singing / vocal music",
                singing_intervals,
                vocals_scaled,
                {"singing"},
                vocal_models,
                (vocal_note,),
                label_names=("vocal_music", "singing"),
                confidence_override=(
                    music_first.vocal_music_confidence
                    if music_first is not None
                    else None
                ),
            )
        if cfg.enable_event_tracks and cfg.single == "all":
            for kind, label in (
                (TrackKind.ANIMAL, "Animal calls"),
                (TrackKind.ENVIRONMENT, "Environment and effects"),
            ):
                make_track(
                    kind.value,
                    kind,
                    label,
                    intervals_for(kind.value),
                    residual_scaled,
                    {kind.value},
                    ("audio-tagger",),
                    (
                        "region-isolated from background residual; not separated from overlapping sounds",
                    ),
                    render_mode=RenderMode.REGION_SLICE,
                )
        if _has_background_speech(
            frames,
            residual_scaled,
            self.sample_rate,
            gain,
            cfg.min_speaker_track_seconds,
        ) or (
            residual_labels_valid
            and missed_dialogue(
                self, speech_tracks, frames, mixture_scaled, residual_scaled, gain
            )
        ):
            warnings.append(SPEECH_IN_BACKGROUND)
        # music-first 还有未归类的人声区间，也提醒一下
        if music_first is not None and any(
            end - start > 0.0 for start, end in music_first.unclassified_intervals
        ):
            warnings.append("possible_unresolved_vocal_activity_in_background")
        self._progress_update("background", 0.99, "背景与事件轨生成完成")
        return rendered, list(dict.fromkeys(warnings))
