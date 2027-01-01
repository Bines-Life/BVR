"""只读复核尚未分给对白或歌声的背景，不更改工程。"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

from .._audio_clock import finite_real, integer, minimum_tagger_samples
from .._soundscape_taxonomy import family_scores
from ..audio import _inverted_stereo, _polarity_dtype, _sample_rate, normalize_level
from ..config import EngineConfig
from ..errors import AudioLoadError, BvrError, ModelError
from ..progress import ProgressTracker
from ..semantic import SemanticAssessor
from ..timeline import Utterance
from .clip_audio import RATE, aligned_samples, split_long_region
from .ordered import ordered_utterances
from .service import _SENTENCE_PUNCTUATION, _VAD_NOISE_PEAK, _detected_regions, _windows

if TYPE_CHECKING:
    from .service import Transcriber
    from .uncovered_project import UncoveredProject


def _native(start: int, rate: int) -> int:
    """原采样时钟上首个不早于指定 16 kHz 采样位置的点。"""
    return (start * rate + RATE - 1) // RATE


def _stereo(stream: sf.SoundFile, first: int, last: int) -> Iterator[np.ndarray]:
    """反相判定也只能使用本次空档中的音频。"""
    stream.seek(first)
    while first < last:
        n = min(last - first, 65536)
        wave = stream.read(n, dtype=_polarity_dtype(stream), always_2d=True)
        if len(wave) != n:
            raise AudioLoadError("无法读取完整的背景声道")
        yield wave
        first += n


def _blocks(
    stream: sf.SoundFile, start_ms: int, end_ms: int
) -> Iterator[tuple[int, np.ndarray]]:
    """不跨已有选区。长空档每次只读至下一处切分所需的上下文。"""
    sr = _sample_rate(stream.samplerate)
    start = start_ms * (RATE // 1000)
    end = min(end_ms * (RATE // 1000), (stream.frames * RATE + sr - 1) // sr)
    if end <= start:
        return
    inverted = stream.channels == 2 and _inverted_stereo(
        _stereo(stream, _native(start, sr), min(stream.frames, _native(end, sr)))
    )
    selected = [(start, end)]
    while start < end:
        stop = min(end, start + 31 * RATE)
        audio = aligned_samples(stream, start, stop, inverted, selected, strict=True)
        if len(audio) != stop - start or not np.isfinite(audio).all():
            raise AudioLoadError("背景音频的采样或时间轴无效")
        # 每次均按整条录音时钟定位，不能在分数采样率上逐段取整累积误差。
        _, cut = next(split_long_region(audio, 0, len(audio)))
        yield start, audio[:cut]
        start += cut


def _spoken(semantic: SemanticAssessor, samples: np.ndarray) -> bool:
    """仅接受有明确语音证据的候选，防止标签缺失或唱词混入。"""
    if len(samples) < minimum_tagger_samples(RATE) or not np.any(samples):
        return False
    # 与分离阶段的说话角色核验保持相同的分数和领先幅度。
    for part in np.array_split(samples, max(1, round(len(samples) / (2.5 * RATE)))):
        normalized = normalize_level(part)
        if not np.any(normalized):
            return False
        labels = semantic.probabilities(normalized, RATE)
        if not isinstance(labels, dict) or not labels:
            raise ModelError("背景对白复核缺少有效的标签结果")
        try:
            invalid = any(
                not isinstance(key, str)
                or not key.strip()
                or not 0 <= finite_real(value, "tag probability") <= 1
                for key, value in labels.items()
            )
        except ValueError as exc:
            raise ModelError("背景对白复核的标签概率无效") from exc
        if invalid:
            raise ModelError("背景对白复核的标签结果无效")
        scores = family_scores(labels)
        speech = scores.pop("speech")
        if speech < 0.68 or max(scores.values()) > speech - 0.18:
            return False
    return True


def _supported(
    semantic: SemanticAssessor, samples: np.ndarray, detected: np.ndarray
) -> bool:
    """有效能量主要来自检测区间，留白和间隙都不能单独支撑候选。"""
    if np.all(detected):
        return _spoken(semantic, samples)
    active = samples[detected]
    if len(active) < minimum_tagger_samples(RATE) or np.ptp(active) <= _VAD_NOISE_PEAK:
        return False
    # 扣掉直流后，检测区间至少贡献一半能量。仅在统计时取出语音，
    # 标签器保留原时间轴，避免拼接产生新边界。
    energy = np.var(active, dtype=np.float64) * len(active)
    if 2 * energy < np.var(samples, dtype=np.float64) * len(samples):
        return False
    isolated = np.where(detected, samples, np.float32(0))
    # 掩码边缘位置有可能主导首个标签窗。只给标签器固定的额外静音，
    # 不能借用相邻音频、补足最短证据、改变重听内容或发布时标。
    return _spoken(semantic, samples) and _spoken(
        semantic, np.pad(isolated, RATE // 10)
    )


def _caption(
    transcriber: Transcriber,
    samples: np.ndarray,
    start: int,
    track_id: str,
    end_ms: int | None = None,
) -> Utterance | None:
    """复听结果虽不发布，仍与首遍识别接受相同的字段和时钟校验。"""
    try:
        row = transcriber._decode(
            samples, start, 0, track_id, None, recording_end_ms=end_ms
        )
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ModelError("背景对白识别结果无效") from exc
    if row is None:
        return None
    try:
        (row,) = ordered_utterances([row])
    except BvrError as exc:
        raise ModelError("背景对白识别结果无效") from exc
    if not row.language or row.language.casefold() == "nospeech":
        return None
    return row


def _content(row: Utterance, padding_ms: int) -> Iterator[tuple[str, int]]:
    punctuation = "".join(_SENTENCE_PUNCTUATION)
    for token in row.tokens:
        term = "".join(
            c for c in token.text.casefold() if c != "▁" and not c.isspace()
        ).rstrip(punctuation)
        if any(c.isalnum() for c in term):
            yield term, token.time_ms - row.start_ms - padding_ms


def _stable_fragment(
    transcriber: Transcriber,
    row: Utterance,
    samples: np.ndarray,
    clipped: int,
) -> bool:
    """短句紧邻已确认的发言时，加静音重听，绝不借用相邻选区。"""
    if not clipped or len(samples) > 2.5 * RATE:
        return True
    repeated = _caption(transcriber, np.pad(samples, RATE // 10), 0, row.track_id)
    # 单侧截断要求判语种稳定。两侧截断还需有同一时刻的正文词元佐证。
    if repeated is None or row.language != repeated.language:
        return False
    if clipped == 1:
        return True
    # 扣除第二遍的前导静音，在原时标允许相差 160 ms。
    retry = list(_content(repeated, 100))
    return any(
        a == b and abs(t - u) <= 160 for a, t in _content(row, 0) for b, u in retry
    )


def _review_block(
    transcriber: Transcriber,
    semantic: SemanticAssessor,
    audio: np.ndarray,
    start: int,
    track_id: str,
    end_ms: int,
    *,
    previous_ms: int | None = None,
    next_ms: int | None = None,
) -> Iterator[Utterance]:
    # 仅 VAD 对轻声尝试提升电平。没有来自相邻选区的上下文。
    try:
        regions = _detected_regions(transcriber._vad, audio, quiet_vad=True)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ModelError("背景语音检测结果无效") from exc
    valid = []
    detected = np.zeros(len(audio), dtype=bool)
    previous = 0
    for a, b in regions:
        try:
            lo = integer(a, "start_sample")
            hi = integer(b, "end_sample")
        except ValueError as exc:
            raise ModelError("背景语音检测区间无效") from exc
        if not previous <= lo < hi <= len(audio):
            raise ModelError("背景语音检测区间越界或重叠")
        previous = hi
        if np.ptp(audio[lo:hi]) > _VAD_NOISE_PEAK:
            valid.append((lo, hi))
            detected[lo:hi] = True
    for left, right in _windows(audio, valid):
        samples = audio[left:right]
        if _supported(semantic, samples, detected[left:right]):
            row = _caption(transcriber, samples, start + left, track_id, end_ms)
            clipped = int(
                previous_ms is not None
                and start + left - previous_ms * (RATE // 1000) < RATE // 10
            ) + int(
                next_ms is not None
                and next_ms * (RATE // 1000) - start - right < RATE // 10
            )
            if row is not None and _stable_fragment(transcriber, row, samples, clipped):
                yield row


def _candidates(
    transcriber: Transcriber, data: UncoveredProject, tracker: ProgressTracker | None
) -> Iterator[Utterance]:
    gaps = [(a, b) for a, b in data.gaps if b - a >= EngineConfig.min_speech_ms]
    if not gaps:
        return
    semantic = transcriber._review_semantic()
    data.check()
    try:
        source = sf.SoundFile(data.audio)
    except (sf.LibsndfileError, OSError, ValueError) as exc:
        raise AudioLoadError("无法打开工程的背景录音") from exc
    with source:
        if (
            source.format not in ("WAV", "WAVEX", "RF64")
            or source.frames != data.frames
            or source.samplerate != data.sample_rate
            or source.channels != data.channels
        ):
            raise AudioLoadError("背景录音与工程信息不一致")
        duration = round(data.frames / data.sample_rate * 1000)
        total = sum(b - a for a, b in gaps)
        done = 0
        for index, (a, b) in enumerate(gaps, 1):
            blocks = _blocks(source, a, b)
            while True:
                try:
                    start, wave = next(blocks)
                except StopIteration:
                    break
                except (sf.LibsndfileError, OSError) as exc:
                    raise AudioLoadError("读取背景录音失败") from exc
                if tracker is not None:
                    position = done + start * 1000 / RATE - a
                    tracker.update(
                        "decode",
                        0.98 * position / total,
                        detail=f"正在复核背景对白，第 {index}/{len(gaps)} 段",
                    )
                yield from _review_block(
                    transcriber,
                    semantic,
                    wave,
                    start,
                    data.track_id,
                    b,
                    previous_ms=a if a > 0 else None,
                    next_ms=b if b < duration else None,
                )
            done += b - a


def review(
    transcriber: Transcriber, project: Path | str, tracker: ProgressTracker | None
) -> tuple[Utterance, ...]:
    from .uncovered_project import uncovered_project

    data = uncovered_project(project)
    if tracker is not None:
        tracker.start("decode", detail="正在复核未分配的背景对白")
    result = ordered_utterances(list(_candidates(transcriber, data, tracker)))
    data.check()
    if tracker is not None:
        try:
            tracker.finish("decode", detail=f"找到 {len(result)} 条待复核字幕")
        except Exception:
            logging.getLogger(__name__).warning(
                "背景复核已完成，进度回调失败", exc_info=True
            )
    return result
