"""定稿解码起音与逐帧活动、端点回看及重放的相互作用。"""

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.asr import SemanticCut, SemanticCutKind, SpeechSpan, TranscriptionStream


class EndpointVad:
    """确认前回看约 300 ms，端点可在帧内，最后一段可由 flush 收口。"""

    def __init__(self, intervals, *, active=True):
        self.intervals = list(intervals)
        self.active = active
        self.audio = np.empty(0, np.float32)
        self.queue = []

    def accept_waveform(self, frame):
        self.audio = np.concatenate((self.audio, frame))
        while self.intervals and self.intervals[0][1] <= len(self.audio):
            self.flush()

    def is_speech_detected(self):
        return bool(
            self.active
            and self.intervals
            and self.intervals[0][0] + 4800 <= len(self.audio)
        )

    @property
    def current_segment(self):
        return SimpleNamespace(start=self.intervals[0][0])

    def empty(self):
        return not self.queue

    @property
    def front(self):
        return self.queue[0]

    def pop(self):
        self.queue.pop(0)

    def flush(self):
        if self.intervals:
            start, end = self.intervals.pop(0)
            self.queue.append(
                SimpleNamespace(start=start, samples=self.audio[start:end])
            )


def _signal(size):
    return np.tile(np.array([9000, -9000], dtype=np.int16), (size + 1) // 2)[:size]


def _decode(pcm, intervals, *, chunk=4096, active=True, **options):
    windows = []

    def check(samples, start):
        end = start + len(samples)
        np.testing.assert_array_equal(samples, pcm[start:end].astype("f") / 32768)
        assert not windows or windows[-1][1] <= start
        windows.append((start, end))
        # 返回 None 的静音或纯标点窗口也必须消耗对应样本。

    stream = TranscriptionStream(
        EndpointVad(intervals, active=active), check, **options
    )
    spans = []
    for pos in range(0, len(pcm), chunk):
        data = pcm[pos : pos + chunk].astype("f") / 32768
        assert stream.accept(data) == ()
        spans.extend(stream.activity.spans)
        data.fill(0)  # 宿主收到返回值后立即复用 PCM。
    activity = stream.activity
    assert stream.flush() == stream.flush() == ()
    return windows, [*spans, *stream.activity.spans], activity, stream.activity


@pytest.mark.parametrize("chunk", [1, 511, 512, 513, 1103, 65536])
@pytest.mark.parametrize("flush", [False, True])
def test_long_utterance_remembers_unaligned_onset_but_does_not_move_activity(
    chunk, flush
):
    pcm = _signal(28003)
    pcm[:1729] //= 2
    end = 30000 if flush else 25100
    args = {"chunk": chunk, "max_speech_seconds": 2, "offset_ms": 2**40}
    plain, *old_clock = _decode(pcm, [(1729, end)], **args)
    actual, *clock = _decode(pcm, [(1729, end)], recover_onset=True, **args)
    assert actual == [(129, min(end, len(pcm)))]
    assert plain == [(1729, min(end, len(pcm)))]
    assert clock == old_clock and clock[-1].speech_ms > 0
    assert len(clock[0]) == 1 and clock[0][0].start_ms == 2**40 + 384


@pytest.mark.parametrize("gap", [1599, 1600, 1601])
@pytest.mark.parametrize("prior", [0, 3000])
def test_requires_entire_unused_prefix_even_after_empty_result(gap, prior):
    intervals = [(0, prior)] if prior else []
    start = gap + prior
    end = start + 1600
    expected = start - 1600 if gap >= 1600 else start
    windows, *_ = _decode(
        _signal(end),
        [*intervals, (start, end)],
        active=False,
        recover_onset=True,
    )
    assert windows == [*intervals, (expected, end)]


@pytest.mark.parametrize(
    "length,lead", [(1599, 0), (1600, 1600), (2496, 1600), (2497, 0), (4096, 0)]
)
def test_limits_apply_to_entire_window_even_if_start_is_only_known_at_flush(
    length, lead
):
    end = 1600 + length
    windows, *_ = _decode(
        _signal(end),
        [(1600, end + 500)],
        max_speech_seconds=4096 / 16000,
        active=False,
        recover_onset=True,
    )
    assert windows == [(1600 - lead, end)]


def test_missing_history_or_late_detection_never_invents_a_prefix():
    args = {"active": False, "recover_onset": True}
    windows, *_ = _decode(_signal(22000), [(1600, 22000)], **args)
    assert windows == [(1600, 22000)]
    windows, *_ = _decode(
        _signal(6600), [(1600, 6600)], max_speech_seconds=0.25, **args
    )
    assert windows == [(1600, 4100), (4100, 6600)]


@pytest.mark.parametrize("interference", ["silent", "dc", "louder"])
def test_do_not_turn_a_quiet_or_constant_window_into_the_previous_speakers_voice(
    interference,
):
    pcm = _signal(9600)
    if interference == "louder":
        pcm[:1600] *= 2
    else:
        pcm[1600:] = 0 if interference == "silent" else 12000
    windows, *_ = _decode(pcm, [(1600, 9600)], recover_onset=True)
    assert windows == [(1600, 9600)]


def test_hard_cut_does_not_take_onset_even_with_lookback():
    vad = EndpointVad([(2048, 99999)])
    hard = []
    stream = TranscriptionStream(
        vad,
        lambda *_: pytest.fail("硬切不走普通解码"),
        recover_onset=True,
        max_speech_seconds=0.512,
        decode_at_limit=lambda x, st: hard.append((st, len(x))),
    )
    stream.accept(_signal(10240))
    assert hard == [(2048, 8192)]
    assert stream.activity.spans == (SpeechSpan(416, 640),)
    assert not stream.flush()


@pytest.mark.parametrize("gap", [1599, 1600, 1601])
def test_semantic_rollback_excludes_old_window_and_recovers_only_replayed_audio(gap):
    class Detector(EndpointVad):
        def reset(self):
            self.__init__([(gap, 20000)])

    class Gate:
        max_trailing_samples = 4096
        received = 0

        def accept(self, frame, *, active):
            self.received += len(frame)
            if self.received == 12288:
                assert active
                return SemanticCut(SemanticCutKind.BACKGROUND, 4096)

        def reset_segment(self):
            pass

    pcm = _signal(20000)
    pcm[:2048] //= 2
    pcm[8192 : 8192 + gap] //= 2
    decoded = []

    def check(samples, start):
        end = start + len(samples)
        np.testing.assert_array_equal(samples, pcm[start:end].astype("f") / 32768)
        decoded.append((start, end))

    stream = TranscriptionStream(
        Detector([(2048, 40000)]),
        check,
        max_speech_seconds=2,
        semantic_gate=Gate(),
        recover_onset=True,
    )
    stream.accept(pcm)
    stream.flush()
    expected = 8192 + gap - (1600 if gap >= 1600 else 0)
    assert decoded == [(2048, 8192), (expected, len(pcm))]
