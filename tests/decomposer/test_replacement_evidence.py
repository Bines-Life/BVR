"""替换已导出的候选前，原轨短音、活动帧和声纹必须有可复核证据。"""

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.decomposer.activity_evidence import confirms_activity
from bvr.decomposer.guide_coverage import preserves_speech
from bvr.decomposer.types import _SpeechCandidate

RATE = 16_000


@pytest.mark.parametrize("location", ["first", "middle", "last"])
def test_preserves_speech_requires_same_wave_even_at_a_quiet_boundary(location):
    x = np.zeros(RATE + 73, dtype="float32")
    x[RATE // 4 : RATE // 3] = 0.2
    start = {"first": 0, "middle": 9_200, "last": len(x) - 160}[location]
    x[start : start + 160] = 0.004
    assert preserves_speech(x, x * 0.5, RATE)
    y = x.copy()
    for replacement in (0, -0.004, 0.0019, np.tile([0.005, -0.005], 80)):
        y[start : start + 160] = replacement
        assert not preserves_speech(x, y, RATE)
        assert preserves_speech(x, y, RATE, relative_floor=0.001)


def test_checks_both_transients_and_syllables_and_rejects_bad_waves():
    x = np.ones(RATE, dtype=np.float32)
    y = x.copy()
    y[1600:1760] = 0  # 单独一段 10ms 被删除，80ms 平均仍好
    assert not preserves_speech(x, y, RATE)
    x[:] = 0.009
    x[:160] = 1  # 短帧峰值下不明显，但整段音节都不见了
    y[:] = x
    y[-1280:] = 0
    assert not preserves_speech(x, y, RATE)
    for bad in (np.zeros_like(x), x[:-1], x * np.nan, np.ma.array(x)):
        assert not preserves_speech(bad, x, RATE)
        assert not preserves_speech(x, bad, RATE)


def activity_fixture(monkeypatch, count, fault=None):
    from bvr.decomposer import activity_identity

    size = 3 * RATE
    voices = np.eye(count)
    centers = 495 + 270 * np.arange(589)
    x = np.ones(size, dtype=np.float32)
    sources = [x] * count
    candidates = [
        _SpeechCandidate(x, ((0, 3, 1.0),), e, 1.0, ("test",)) for e in voices
    ]

    def read(signals, offset):
        axis = centers[(centers >= offset) & (centers < size + offset)] - offset
        labels = np.zeros((len(signals), len(axis), 3), dtype=bool)
        labels[:, :, 0] = labels[0, :, 1] = labels[1 + count :, :, 1] = True
        if fault == "truncated" and offset:
            return labels[:, :-1], axis[:-1], 270 / RATE
        if fault == "masked":
            labels = np.ma.array(labels)
        return labels, axis, 270 / RATE

    def match(own, other, rivals):
        return (1.0, 0.0, np.nan if fault == "margin" else 1.0)

    vectors = [v for v in voices for _ in range(2)]
    if fault == "vector":
        vectors[-1] = np.full(count, np.nan)
    if fault == "dimension":
        vectors[-1] = np.ones(count + 1)
    monkeypatch.setattr(
        activity_identity, "_embed_engine_bounded", lambda *_: vectors.pop(0)
    )
    engine = SimpleNamespace(
        sample_rate=RATE,
        _diarizer=SimpleNamespace(local_activity=read),
        _target_match=match,
        _match_passes_consistency=lambda *_: True,
    )
    return engine, x, sources, candidates


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize(
    "fault", [None, "truncated", "masked", "margin", "vector", "dimension"]
)
def test_strict_activity_requires_two_complete_observations_and_finite_identity(
    monkeypatch, count, fault
):
    inputs = activity_fixture(monkeypatch, count, fault)
    assert confirms_activity(*inputs, strict=True) is (fault is None)


def test_strict_replacement_cannot_use_the_short_interjection_exception(monkeypatch):
    from bvr.decomposer import activity_evidence

    monkeypatch.setattr(
        activity_evidence, "retained_voice_with_interjection", lambda *_: True
    )
    monkeypatch.setattr(activity_evidence, "holds_identity", lambda *_, **__: False)
    inputs = activity_fixture(monkeypatch, 2)
    assert confirms_activity(*inputs)
    assert not confirms_activity(*inputs, strict=True)


def test_strict_replacement_requires_whole_wave_and_matching_embedding(monkeypatch):
    engine, x, sources, candidates = activity_fixture(monkeypatch, 3)
    for bad in (x[:-1], x * np.nan, np.ma.array(x)):
        assert not confirms_activity(engine, x, [bad, x, x], candidates, strict=True)
    for bad in (np.ones(2), np.zeros(3), np.ma.array(np.ones(3))):
        candidates[1].embedding = bad
        assert not confirms_activity(engine, x, sources, candidates, strict=True)
