"""流式语义安全切段的单元测试喵。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.asr import (
    SemanticActivityGate,
    SemanticCut,
    SemanticCutKind,
    SemanticCutPolicy,
    SpeechSpan,
    TranscriptionStream,
    Utterance,
)
from bvr.asr.activity import classify_semantic_frame
from bvr.soundscape import SoundscapeAnalyzer, SoundscapeFrame


class ScriptedAssessor:
    """按调用顺序返回预设 AudioSet 概率，用来驱动真实的 SoundscapeAnalyzer喵。"""

    def __init__(self, responses: list[dict[str, float]]) -> None:
        self._responses = responses
        self.calls = 0

    def probabilities(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> dict[str, float]:
        index = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return dict(self._responses[index])


class AlwaysSpeechVad:
    """一直报告语音、只能靠 flush 收口的假 VAD喵。"""

    def __init__(self) -> None:
        self._queue: list[SimpleNamespace] = []
        self._speech = False
        self._start = 0
        self._samples: list[np.ndarray] = []
        self._received = 0
        self.flushes = 0

    def accept_waveform(self, frame: np.ndarray) -> None:
        if not self._speech:
            self._speech = True
            self._start = self._received
        self._received += len(frame)
        self._samples.append(np.asarray(frame, dtype=np.float32).copy())

    def empty(self) -> bool:
        return not self._queue

    @property
    def front(self) -> SimpleNamespace:
        return self._queue[0]

    def pop(self) -> None:
        self._queue.pop(0)

    def flush(self) -> None:
        self.flushes += 1
        if self._speech and self._samples:
            self._queue.append(
                SimpleNamespace(start=self._start, samples=np.concatenate(self._samples))
            )
            self._speech = False
            self._samples.clear()

    def reset(self) -> None:
        self._queue.clear()
        self._speech = False
        self._start = 0
        self._samples.clear()
        self._received = 0

    def is_speech_detected(self) -> bool:
        return self._speech


def _make_gate(
    responses: list[dict[str, float]],
    *,
    window_seconds: float = 0.032,
    hop_seconds: float = 0.016,
    min_safe_windows: int = 2,
    min_active_seconds: float = 0.0,
) -> tuple[SemanticActivityGate, ScriptedAssessor]:
    policy = SemanticCutPolicy(
        window_seconds=window_seconds,
        hop_seconds=hop_seconds,
        min_safe_windows=min_safe_windows,
        min_active_seconds=min_active_seconds,
    )
    assessor = ScriptedAssessor(responses)
    analyzer = SoundscapeAnalyzer(
        assessor,
        window_seconds=policy.window_seconds,
        hop_seconds=policy.window_seconds,
        confidence_threshold=0.0,
    )
    return SemanticActivityGate(analyzer, policy), assessor


def _decode(samples: np.ndarray, start: int) -> Utterance:
    return Utterance(
        "mic",
        None,
        round(start * 1000 / 16000),
        round((start + len(samples)) * 1000 / 16000),
        "背景",
        "zh",
        (),
    )


def test_semantic_windows_and_hops_must_span_at_least_one_sample():
    for duration in (1e-320, 1e-6, np.nextafter(1 / 16000, 0)):
        with pytest.raises(ValueError, match="window_seconds"):
            SemanticCutPolicy(window_seconds=duration, hop_seconds=duration)
        with pytest.raises(ValueError, match="hop_seconds"):
            SemanticCutPolicy(hop_seconds=duration)


@pytest.mark.parametrize("duration", [1 / 16000, 1.7 / 16000, 0.03199, 0.032 - 1e-12])
def test_custom_semantic_analyzer_processes_a_rounded_window_once(duration):
    policy = SemanticCutPolicy(window_seconds=duration, hop_seconds=duration)
    assessor = ScriptedAssessor([{"Speech": 1.0}])
    analyzer = SoundscapeAnalyzer(
        assessor, window_seconds=duration, hop_seconds=duration
    )
    gate = SemanticActivityGate(analyzer, policy)
    samples = round(duration * 16000)
    assert policy.window_seconds == policy.hop_seconds == samples / 16000
    assert gate.accept(np.ones(samples, dtype=np.float32), active=True) is None
    assert assessor.calls == 1


def test_semantic_cut_classification_only_accepts_clear_background_or_music() -> None:
    """纯背景、纯音乐可切；语音、歌声、音乐模糊带和边界值都继续收集喵。"""
    policy = SemanticCutPolicy()
    background = SoundscapeFrame(
        0,
        1,
        "environment",
        0.8,
        0.05,
        scores=(("music", 0.10), ("singing", 0.01), ("environment", 0.8)),
    )
    music = SoundscapeFrame(
        0,
        1,
        "music",
        0.8,
        0.05,
        scores=(("music", 0.80), ("singing", 0.01), ("environment", 0.01)),
    )
    speech = SoundscapeFrame(
        0, 1, "music", 0.1, 0.90, scores=(("music", 0.10), ("singing", 0.01))
    )
    singing = SoundscapeFrame(
        0, 1, "singing", 0.8, 0.05, scores=(("music", 0.80), ("singing", 0.80))
    )
    ambiguous = SoundscapeFrame(
        0, 1, "music", 0.35, 0.05, scores=(("music", 0.35), ("singing", 0.01))
    )
    assert classify_semantic_frame(background, policy) is SemanticCutKind.BACKGROUND
    assert classify_semantic_frame(music, policy) is SemanticCutKind.MUSIC
    assert classify_semantic_frame(speech, policy) is None
    assert classify_semantic_frame(singing, policy) is None
    assert classify_semantic_frame(ambiguous, policy) is None
    # 正好踩在门限上时按保守方向处理。
    boundary_speech = SoundscapeFrame(
        0, 1, "environment", 0.0, 0.15, scores=(("music", 0.0), ("singing", 0.0))
    )
    boundary_singing = SoundscapeFrame(
        0, 1, "environment", 0.0, 0.05, scores=(("music", 0.0), ("singing", 0.15))
    )
    boundary_music = SoundscapeFrame(
        0, 1, "music", 0.50, 0.05, scores=(("music", 0.50), ("singing", 0.01))
    )
    assert classify_semantic_frame(boundary_speech, policy) is None
    assert classify_semantic_frame(boundary_singing, policy) is None
    assert classify_semantic_frame(boundary_music, policy) is SemanticCutKind.MUSIC
    # 带音乐说话时语音概率偶尔掉到 0.2 附近，不能当成纯音乐提前收口。
    speech_over_music = SoundscapeFrame(
        0, 1, "music", 0.90, 0.20, scores=(("music", 0.90), ("singing", 0.01))
    )
    assert classify_semantic_frame(speech_over_music, policy) is None


def test_semantic_gate_requires_consecutive_safe_windows_and_rearms_after_unsafe() -> None:
    """连续两个安全窗才触发；触发后要重新看到非安全窗才会再次允许收口喵。"""
    background = {"Speech": 0.05, "Music": 0.05, "Singing": 0.01, "White noise": 0.8}
    speech = {"Speech": 0.90, "Music": 0.01, "Singing": 0.01}
    gate, assessor = _make_gate(
        [background, background, background, speech, background, background]
    )
    frame = np.zeros(512, np.float32)

    assert gate.accept(frame, active=True) is None
    assert gate.armed is True
    first = gate.accept(frame, active=True)
    assert first == SemanticCut(SemanticCutKind.BACKGROUND, trailing_samples=512)
    assert gate.armed is False
    # 连续安全内容在解除武装后不会重复触发。
    assert gate.accept(frame, active=True) is None
    assert gate.armed is False
    # 出现真实说话后重新武装，再连续两个安全窗才允许下一次收口。
    assert gate.accept(frame, active=True) is None
    assert gate.armed is True
    assert gate.accept(frame, active=True) is None
    second = gate.accept(frame, active=True)
    assert second == SemanticCut(SemanticCutKind.BACKGROUND, trailing_samples=512)
    assert assessor.calls == 6


def test_semantic_gate_skips_inference_when_inactive_and_resets_confirmation() -> None:
    """VAD 没有活动段时不跑语义模型，并且重新开始语音段后安全计数从零算喵。"""
    background = {"Speech": 0.05, "Music": 0.05, "Singing": 0.01, "White noise": 0.8}
    gate, assessor = _make_gate([background, background, background])
    frame = np.zeros(512, np.float32)

    assert gate.accept(frame, active=False) is None
    assert gate.accept(frame, active=False) is None
    assert assessor.calls == 0

    assert gate.accept(frame, active=True) is None
    assert assessor.calls == 1
    # VAD 自然结束后计数清零，下一次活动段需要重新连续确认两个窗口。
    assert gate.accept(frame, active=False) is None
    assert gate.accept(frame, active=True) is None
    cut = gate.accept(frame, active=True)
    assert cut is not None and cut.kind is SemanticCutKind.BACKGROUND
    assert assessor.calls == 3


def test_semantic_gate_enforces_min_active_seconds_before_cutting() -> None:
    """当前语音段不足最短持续时间时不收口，达标后切点仍不早于安全窗结束喵。"""
    background = {"Speech": 0.05, "Music": 0.05, "Singing": 0.01, "White noise": 0.8}
    gate, assessor = _make_gate([background] * 4, min_active_seconds=0.1)
    frame = np.zeros(512, np.float32)

    assert gate.accept(frame, active=True) is None
    assert gate.accept(frame, active=True) is None
    assert gate.accept(frame, active=True) is None
    cut = gate.accept(frame, active=True)
    assert cut is not None and cut.kind is SemanticCutKind.BACKGROUND
    # 最短持续 0.1 秒等于 1600 点，早于 2048 点确认帧；流层会再对齐到整帧边界。
    assert cut.trailing_samples == 448
    assert assessor.calls == 4


def test_semantic_gate_treats_empty_assessor_output_as_unknown() -> None:
    """模型没有返回任何标签时按无法确认处理，不能误判成纯背景喵。"""
    gate, assessor = _make_gate([{}])
    frame = np.zeros(512, np.float32)

    assert gate.accept(frame, active=True) is None
    assert gate.last_kind is None
    assert assessor.calls == 1


def test_stream_semantic_cut_finalizes_early_once_and_stays_disarmed() -> None:
    """持续底噪被语义门控确认后提前收口一次，不会每个窗口都切出空字幕喵。"""
    background = {"Speech": 0.05, "Music": 0.05, "Singing": 0.01, "White noise": 0.8}
    gate, assessor = _make_gate([background])
    vad = AlwaysSpeechVad()
    stream = TranscriptionStream(
        vad,
        _decode,
        max_speech_seconds=8.0,
        semantic_gate=gate,
    )

    pcm = np.full(512 * 10, 0.1, np.float32)
    captions = stream.accept(pcm)
    assert len(captions) == 1
    assert (captions[0].start_ms, captions[0].end_ms) == (0, 32)
    assert assessor.calls == 10
    assert stream.activity.spans == (SpeechSpan(0, 32),)
    # 回退到安全窗结束后，尾随音频重放进新 VAD 段，门控保持解除武装。
    assert stream.activity.speech_detected is True
    assert stream.activity.started_ms == 32
    assert stream.activity.active_ms == 288
    assert stream.activity.speech_ms == 320
    assert vad.flushes == 1

    tail = stream.flush()
    assert len(tail) == 1
    assert (tail[0].start_ms, tail[0].end_ms) == (32, 320)
    assert stream.activity.spans == (SpeechSpan(32, 320),)
    assert vad.flushes == 2


def test_stream_semantic_rollback_preserves_trailing_audio_and_spans() -> None:
    """回退切点不能丢掉尾随帧：旧段在安全窗结束处收口，新起音完整留给新段喵。"""
    background = {"Speech": 0.05, "Music": 0.05, "Singing": 0.01, "White noise": 0.8}
    gate, assessor = _make_gate(
        [background, background],
        window_seconds=0.064,
        hop_seconds=0.032,
        min_safe_windows=2,
    )
    vad = AlwaysSpeechVad()
    decoded: list[tuple[int, int, float]] = []

    def decode(samples: np.ndarray, start: int) -> Utterance:
        decoded.append((start, len(samples), float(samples[0])))
        return _decode(samples, start)

    stream = TranscriptionStream(vad, decode, semantic_gate=gate)
    pcm = np.concatenate(
        [
            np.full(512, 0.1, np.float32),
            np.full(512, 0.1, np.float32),
            np.full(512, 0.9, np.float32),
        ]
    )
    captions = stream.accept(pcm)
    assert [(caption.start_ms, caption.end_ms) for caption in captions] == [(0, 64)]
    assert stream.activity.spans == (SpeechSpan(0, 64),)
    assert stream.activity.speech_detected is True
    assert stream.activity.started_ms == 64
    assert stream.activity.active_ms == 32
    assert stream.activity.speech_ms == 96
    assert decoded[0][0] == 0 and decoded[0][1] == 1024
    assert decoded[0][2] == pytest.approx(0.1)
    assert assessor.calls == 2

    tail = stream.flush()
    assert [(caption.start_ms, caption.end_ms) for caption in tail] == [(64, 96)]
    assert decoded[1][0] == 1024 and decoded[1][1] == 512
    assert decoded[1][2] == pytest.approx(0.9)
    assert stream.activity.spans == (SpeechSpan(64, 96),)


def test_stream_semantic_gate_stays_disarmed_on_long_background() -> None:
    """长时间连续背景只提前收口一次，重放缓冲也不会随活动段无限增长喵。"""
    background = {"Speech": 0.05, "Music": 0.05, "Singing": 0.01, "White noise": 0.8}
    gate, _ = _make_gate([background])
    vad = AlwaysSpeechVad()
    stream = TranscriptionStream(
        vad,
        _decode,
        max_speech_seconds=8.0,
        semantic_gate=gate,
    )

    captions = stream.accept(np.full(512 * 100, 0.1, np.float32))
    assert len(captions) == 1
    assert vad.flushes == 1
    assert len(stream._segment_frames) <= 4
    assert len(stream.flush()) == 1
    assert vad.flushes == 2


def test_stream_aligns_semantic_cut_to_vad_frame_boundary() -> None:
    """最短持续时间把切点推到非整帧位置时，流层向下对齐到整帧边界再重放喵。"""
    background = {"Speech": 0.05, "Music": 0.05, "Singing": 0.01, "White noise": 0.8}
    gate, _ = _make_gate(
        [background],
        hop_seconds=0.032,
        min_safe_windows=1,
        min_active_seconds=0.05,
    )
    vad = AlwaysSpeechVad()
    decoded: list[tuple[int, int, float]] = []

    def decode(samples: np.ndarray, start: int) -> Utterance:
        decoded.append((start, len(samples), float(samples[0])))
        return _decode(samples, start)

    stream = TranscriptionStream(vad, decode, semantic_gate=gate)
    pcm = np.concatenate(
        [np.full(512, 0.1, np.float32), np.full(512, 0.2, np.float32)]
    )
    captions = stream.accept(pcm)
    assert [(caption.start_ms, caption.end_ms) for caption in captions] == [(0, 32)]
    assert stream.activity.spans == (SpeechSpan(0, 32),)
    assert stream.activity.started_ms == 32
    assert decoded[0][0] == 0 and decoded[0][1] == 512

    stream.flush()
    assert decoded[1][0] == 512 and decoded[1][1] == 512
    assert decoded[1][2] == pytest.approx(0.2)


def test_stream_semantic_gate_leaves_speech_to_vad_and_max_fallback() -> None:
    """语义门控看到说话时绝不提前切，仍由 VAD 端点或单段上限兜底喵。"""
    speech = {"Speech": 0.90, "Music": 0.01, "Singing": 0.01}
    gate, assessor = _make_gate([speech])
    vad = AlwaysSpeechVad()
    stream = TranscriptionStream(
        vad,
        _decode,
        max_speech_seconds=0.096,
        semantic_gate=gate,
    )

    captions = stream.accept(np.full(512 * 5, 0.1, np.float32))
    assert len(captions) == 1
    assert (captions[0].start_ms, captions[0].end_ms) == (0, 96)
    assert assessor.calls == 5
    assert gate.last_kind is None
    assert stream.activity.spans == (SpeechSpan(0, 96),)


def test_semantic_gate_requires_same_kind_across_confirmation_windows() -> None:
    """纯音乐与纯背景来回跳变时重新计数，连续四个同类窗口才收口喵。"""
    music = {"Speech": 0.02, "Music": 0.90, "Singing": 0.01}
    background = {"Speech": 0.02, "Music": 0.05, "Singing": 0.01, "White noise": 0.8}
    gate, assessor = _make_gate(
        [music, background, music, music, music, music],
        min_safe_windows=4,
    )
    frame = np.zeros(512, np.float32)

    # 第 2 个窗口从纯音乐跳到纯背景，第 3 个又跳回纯音乐，都要重新计数。
    for _ in range(5):
        assert gate.accept(frame, active=True) is None
    cut = gate.accept(frame, active=True)
    assert cut == SemanticCut(SemanticCutKind.MUSIC, trailing_samples=3 * 512)
    assert assessor.calls == 6


def test_default_semantic_policy_needs_four_windows_before_early_cut() -> None:
    """默认策略要连续四个同类安全窗才提前收口，三个窗口仍然继续收集喵。"""
    policy = SemanticCutPolicy()
    assert policy.min_safe_windows == 4
    assert policy.speech_threshold == 0.15
    music = {"Speech": 0.05, "Music": 0.90, "Singing": 0.01}
    gate, _ = _make_gate([music] * 4, min_safe_windows=policy.min_safe_windows)
    frame = np.zeros(512, np.float32)

    assert gate.accept(frame, active=True) is None
    assert gate.accept(frame, active=True) is None
    assert gate.accept(frame, active=True) is None
    cut = gate.accept(frame, active=True)
    assert cut is not None and cut.kind is SemanticCutKind.MUSIC
    assert cut.trailing_samples == 3 * 512


class LookbackVad(AlwaysSpeechVad):
    """确认首段语音前回看两帧，之后连续发声。"""

    onset_reads = 0

    def is_speech_detected(self) -> bool:
        return self._speech and self._received > 1024

    @property
    def current_segment(self) -> SimpleNamespace:
        self.onset_reads += 1
        return SimpleNamespace(start=self._start)


def test_flush_detects_first_speech_in_partial_frame_and_excludes_padding():
    stream = TranscriptionStream(LookbackVad(), _decode, offset_ms=1000)
    assert stream.accept(np.full(1024 + 192, 0.1, np.float32)) == ()
    assert not stream.activity.contains_speech
    (caption,) = stream.flush()
    # 解码拿到回看的 64 ms，activity 只统计 VAD 处于活动状态的末尾 12 ms。
    assert (caption.start_ms, caption.end_ms) == (0, 76)
    assert stream.activity.spans == (SpeechSpan(1064, 1076),)
    assert stream.activity.contains_speech and stream.activity.speech_ms == 12
    assert not stream.activity.speech_detected
    snapshot = stream.activity
    assert stream.flush() == () and stream.activity == snapshot


def test_flush_does_not_extend_activity_into_a_silent_partial_frame():
    class TailSilenceVad(AlwaysSpeechVad):
        def accept_waveform(self, frame):
            if np.any(frame):
                super().accept_waveform(frame)
            else:
                self.flush()

    stream = TranscriptionStream(TailSilenceVad(), _decode)
    stream.accept(np.full(1024, 0.1, np.float32))
    stream.accept(np.zeros(128, np.float32))
    (caption,) = stream.flush()
    assert caption.end_ms == stream.activity.speech_ms == 64
    assert stream.activity.spans == (SpeechSpan(0, 64),)


@pytest.mark.parametrize("cap", [2048, 1920, 480, 71])
@pytest.mark.parametrize("with_onset", [True, False])
def test_hard_cut_respects_lookback_and_sample_budget_for_any_chunking(cap, with_onset):
    class MissingOnsetVad(LookbackVad):
        current_segment = None

    pcm = np.linspace(0.1, 0.9, 512 * 18 + 128, dtype=np.float32)
    expected = None
    for chunk in (len(pcm), 512, 1103):
        decoded = []

        def decode(samples, start, decoded=decoded):
            assert 0 < len(samples) <= cap
            np.testing.assert_array_equal(samples, pcm[start : start + len(samples)])
            assert start == (decoded[-1] if decoded else 0)
            decoded.append(start + len(samples))
            return _decode(samples, start)

        vad = LookbackVad() if with_onset else MissingOnsetVad()
        stream = TranscriptionStream(vad, decode, max_speech_seconds=cap / 16000)
        for pos in range(0, len(pcm), chunk):
            stream.accept(pcm[pos : pos + chunk])
            assert not stream._segment_frames
        stream.flush()
        assert decoded[-1] == len(pcm)
        assert stream.activity.speech_ms == round((len(pcm) - 1024) / 16)
        if with_onset and cap >= 1536:
            # 读一次实际起点，尽可能填满上限，不因确认延迟切成两个短句。
            assert decoded[0] == cap // 512 * 512
            assert vad.onset_reads == len(decoded)
        if expected is not None:
            assert decoded == expected
        expected = decoded


def test_semantic_rollback_then_hard_cut_preserves_absolute_start():
    class TimedVad(AlwaysSpeechVad):
        @property
        def current_segment(self):
            return SimpleNamespace(start=self._start)

    gate, _ = _make_gate([{"Speech": 0.01, "White noise": 0.9}])
    pcm = np.linspace(0.1, 0.9, 512 * 8 + 128, dtype=np.float32)
    decoded = []

    def decode(samples, start):
        np.testing.assert_array_equal(samples, pcm[start : start + len(samples)])
        decoded.append((start, start + len(samples)))

    stream = TranscriptionStream(
        TimedVad(), decode, max_speech_seconds=0.1, semantic_gate=gate
    )
    stream.accept(pcm)
    stream.flush()
    assert decoded == [(0, 512), (512, 2048), (2048, 3584), (3584, len(pcm))]
    assert stream.activity.speech_ms == round(len(pcm) / 16)


def test_natural_end_clips_lookback_overlap_and_unprocessed_padding():
    class PaddedVad(AlwaysSpeechVad):
        def accept_waveform(self, frame):
            # 每帧独立定稿，后一段带回看，两段均带未来补零。
            lookback = min(128, self._received)
            self._queue.append(
                SimpleNamespace(
                    start=self._received - lookback,
                    samples=np.pad(frame, (lookback, 128)),
                )
            )
            self._received += len(frame)

    pcm = np.linspace(0.1, 0.9, 1024, dtype=np.float32)
    for chunk in (512, 1024):
        seen = []
        stream = TranscriptionStream(
            PaddedVad(), lambda samples, start, seen=seen: seen.append(samples)
        )
        for pos in range(0, len(pcm), chunk):
            stream.accept(pcm[pos : pos + chunk])
        stream.flush()
        np.testing.assert_array_equal(np.concatenate(seen), pcm)
