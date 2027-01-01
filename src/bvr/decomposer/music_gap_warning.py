"""仅在未分配的配乐区间复核可能遗漏的对白。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .._audio_clock import finite_real, integer
from ..audio import rms_dbfs
from ..errors import ModelError
from ..soundscape import SoundscapeAnalyzer, SoundscapeFrame
from ..timeline import TrackKind
from ..vad import SpeechSegment
from .context import _DecomposerContext
from .types import _RenderedTrack


class MusicGapAnalyzer(SoundscapeAnalyzer):
    """只对可能触发配乐提示的帧留一个可信性标志，不改变事件分数。"""

    labels_valid = True

    def _family_scores(self, probabilities: dict[str, float]) -> dict[str, float]:
        scores = super()._family_scores(probabilities)
        if not self.labels_valid or scores["speech"] < 0.65 or scores["music"] < 0.65:
            return scores
        # 大类取 max(0, p)，歌声的负数或 NaN 会与真实的低分混淆。
        try:
            self.labels_valid = {
                "Speech",
                "Music",
                "Singing",
            } <= probabilities.keys() and all(
                isinstance(label, str)
                and label.strip()
                and 0 <= finite_real(p, "标签概率") <= 1
                for label, p in probabilities.items()
            )
        except (ValueError, TypeError, OverflowError):
            self.labels_valid = False
        return scores


def _speech_with_music(frame: SoundscapeFrame) -> bool:
    # AudioSet 可以同时检出音乐和对白。两者都要有强证据，其余类别仍须明显更弱。
    scores = dict(frame.scores)
    speech = finite_real(frame.speech_probability, "语音概率")
    return (
        frame.family != "singing"
        and len(scores) == len(frame.scores)
        and 0 <= finite_real(frame.confidence, "非语音概率") <= 1
        and all(
            isinstance(k, str) and k.strip() and 0 <= finite_real(v, "标签概率") <= 1
            for k, v in scores.items()
        )
        and 0.65 <= speech <= 1
        and scores.get("music", 0) >= 0.65
        and scores.get("singing", 1) < 0.10
        and all(
            0 <= finite_real(v, "歌声概率") < 0.10
            for k, v in frame.events
            if k == "Singing"
        )
        and all(k == "music" or speech > v + 0.10 for k, v in scores.items())
    )


def _gaps(
    tracks: Sequence[_RenderedTrack],
    frames: Sequence[SoundscapeFrame],
    mixture: Sequence[SoundscapeFrame],
    size: int,
    rate: int,
) -> list[tuple[int, int]]:
    """取两套标签同意且所有已交付对白都未占用的连续采样区间。"""
    blocked = []
    duration_ms = round(size * 1000 / rate)
    for track in tracks:
        for clip in track.clips:
            start = integer(clip.start_ms, "片段起点")
            end = integer(clip.end_ms, "片段终点")
            if not 0 <= start < end <= duration_ms:
                return []
            blocked.append((round(start * rate / 1000), round(end * rate / 1000)))
    last = 0
    for f, m in zip(frames, mixture, strict=True):
        if not isinstance(f, SoundscapeFrame) or not isinstance(m, SoundscapeFrame):
            return []
        a, b = round(f.start * rate), round(f.end * rate)
        if a != last or not a < b <= size or (m.start, m.end) != (f.start, f.end):
            return []
        if not (_speech_with_music(f) and _speech_with_music(m)):
            blocked.append((a, b))
        last = b
    if last != size:
        return []
    gaps = []
    cursor = 0
    for a, b in sorted(blocked):
        if a > cursor:
            gaps.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < size:
        gaps.append((cursor, size))
    return gaps


def missed_dialogue(
    engine: _DecomposerContext,
    tracks: Sequence[_RenderedTrack],
    frames: Sequence[SoundscapeFrame],
    mixture: np.ndarray,
    residual: np.ndarray,
    gain: float,
) -> bool:
    """仅复用已有标签和 VAD。没有把握时保留原警告及分轨结果。"""
    state, cfg, rate = engine._music_first_state, engine.config, engine.sample_rate
    minimum = max(1.5, cfg.min_speaker_track_seconds)
    if (
        not tracks
        or not frames
        or state is None
        or state.route != "turn_grouping"
        or cfg.single != "all"
        or not cfg.enable_music_separation
        or state.unresolved_overlap
        or state.unclassified_intervals
        or state.vocal_music_intervals
        or state.singing_rendered is not None
        or not 0 < gain < np.inf
        or residual.shape != mixture.shape
        or any(
            t.kind != TrackKind.SPEECH or not t.clips or t.audio.shape != residual.shape
            for t in tracks
        )
    ):
        return False
    try:
        gaps = _gaps(tracks, frames, state.mixture_frames, len(residual), rate)
    except (TypeError, ValueError, OverflowError):
        return False
    if sum(b - a for a, b in gaps) / rate < minimum:
        return False
    count = 0
    # 分段送检，避免旁边已交付的对白影响空档。回调异常原样交还给调用方。
    for left, right in gaps:
        for start in range(left, right, 8 * rate):
            end = min(right, start + 8 * rate)
            # 区间内原混与残差须逐点相同；逐条检查，防止两轨反相抵消。
            audio = residual[start:end]
            if (
                not np.isfinite(audio).all()
                or np.ptp(audio) == 0
                or np.max(np.abs(audio)) < gain * 10 ** (-55.0 / 20)
                or not np.array_equal(audio, mixture[start:end])
                or any(np.any(t.audio[start:end]) for t in tracks)
            ):
                continue
            engine._progress_update(
                "background",
                None,
                f"正在复核配乐中的未分配对白（{start / rate:.3f} 秒处）",
            )
            try:
                segments = engine._segmenter.segments(audio.copy(), rate)
            except (
                ModelError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                ArithmeticError,
                AttributeError,
                LookupError,
            ):
                return False
            try:
                last = 0
                for seg in segments:
                    if not isinstance(seg, SpeechSegment):
                        return False
                    a = integer(seg.start_sample, "VAD 起点")
                    b = integer(seg.end_sample, "VAD 终点")
                    if not last <= a < b <= len(audio):
                        return False
                    last = b
                    level = rms_dbfs(audio[a:b] / gain)
                    if level is not None and level >= -55.0:
                        count += b - a
            except (TypeError, ValueError, OverflowError):
                return False
            if count / rate >= minimum:
                return True
    return False
