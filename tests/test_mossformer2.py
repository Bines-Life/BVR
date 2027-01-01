"""离线 SDK 契约，使用确定的双路信号代替本地私有权重。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event, RLock
from unittest.mock import Mock

import numpy as np
import pytest

from bvr import (
    BvrError,
    ModelError,
    ModelUnavailableError,
    PairSeparationError,
    PipelineCancelledError,
)
from bvr.separation import MossFormer2Separator
from bvr.separation import _pair_kernel as kernel

RATE = 16_000
WINDOW = 4 * RATE


def _pair(n=WINDOW):
    t = np.arange(n) / RATE
    return (0.16 * np.sin(2 * np.pi * np.outer([250, 400], t))).astype("f")


@pytest.fixture
def engine(monkeypatch):
    session = Mock()

    def create(self, path, *, num_threads):
        assert path == "test.onnx" and num_threads == 3
        self._session = session
        self._lock = RLock()

    monkeypatch.setattr(kernel.PairKernel, "__init__", create)
    return MossFormer2Separator("test.onnx", num_threads=3), session


def test_requires_explicit_weights(tmp_path):
    with pytest.raises(ModelUnavailableError):
        MossFormer2Separator(tmp_path / "absent.onnx")
    assert not list(tmp_path.iterdir())
    assert issubclass(PairSeparationError, BvrError)


@pytest.mark.parametrize("length", [5120, 16003, WINDOW, WINDOW + 1, 127119, 128000])
def test_use_exact_clock_and_private_buffers(engine, length):
    from bvr.separation._pair_stitch import window_starts

    api, session = engine
    truth = _pair(length)
    x = truth.sum(0)
    backing = np.zeros(2 * length, dtype=">f4")
    request = backing[::-2]
    request[:] = x
    request.flags.writeable = False
    starts = window_starts(length)
    events = []

    def notify(event):
        assert event.stage == "speech" and not event.busy
        assert session.run.call_count == len(events)
        events.append(event.fraction)
        backing[:] = np.nan

    def run(names, inputs):
        start = starts[session.run.call_count - 1]
        expected = np.zeros((2, WINDOW), dtype="f")
        chunk = truth[:, start : start + WINDOW]
        expected[:, : chunk.shape[1]] = chunk
        np.testing.assert_array_equal(inputs["mix"][0], expected.sum(0))
        expected[:, chunk.shape[1] :] = 1e8  # 补零区不能用于估计增益
        if start and session.run.call_count % 2 == 0:
            expected = expected[::-1]
        return [expected * (50 + session.run.call_count)]

    session.run.side_effect = run
    a, b = api.separate(request, sample_rate=np.int64(RATE), progress=notify)
    assert events == [i / len(starts) for i in range(len(starts) + 1)]
    for wave in a, b:
        assert wave.dtype == np.float32 and wave.shape == (length,)
        assert wave.flags.owndata and wave.flags.writeable and wave.flags.c_contiguous
        assert not np.shares_memory(wave, backing)
    assert not np.shares_memory(a, b)
    np.testing.assert_allclose([a, b], truth, atol=1e-6)


@pytest.mark.parametrize(
    ("x", "error"),
    [
        ([], TypeError),
        (np.zeros(WINDOW, dtype=np.int16), TypeError),
        (np.zeros(WINDOW), TypeError),
        (np.ma.array(_pair()[0], mask=False), TypeError),
        (np.array(0, dtype="f"), ValueError),
        (_pair(), ValueError),
        (_pair()[0, :, None], ValueError),
        *[
            (np.array([v], dtype="f"), ValueError)
            for v in [np.nan, np.inf, -np.inf, -1.1, 1.1]
        ],
        (np.array([], dtype="f"), PairSeparationError),
        (_pair(5119)[0], PairSeparationError),
        (np.zeros(WINDOW, dtype="f"), PairSeparationError),
        (np.full(WINDOW, 0.25, dtype="f"), PairSeparationError),
    ],
)
def test_no_model_or_progress_for_invalid_recording(engine, x, error):
    api, session = engine
    report = Mock()
    with pytest.raises(error):
        api.separate(x, sample_rate=RATE, progress=report)
    report.assert_not_called()
    session.run.assert_not_called()


@pytest.mark.parametrize(
    "rate", [False, 16000.0, 8000, 48000, "16000", np.uint64(65536 + RATE)]
)
def test_rate_must_be_explicit_and_preserved(engine, rate):
    api, session = engine
    x = _pair()[0]
    with pytest.raises(ValueError):
        api.separate(x, sample_rate=rate)
    with pytest.raises(TypeError):
        api.separate(x)
    for keyword in ("progress", "cancel"):
        with pytest.raises(TypeError):
            api.separate(x, sample_rate=RATE, **{keyword: False})
    session.run.assert_not_called()


def test_skip_empty_lead_and_reject_unlinked_halves(engine):
    api, session = engine
    y = _pair(2 * WINDOW)
    y[:, :WINDOW] = 0
    session.run.side_effect = [[y[:, WINDOW // 2 : WINDOW * 3 // 2]], [y[:, WINDOW:]]]
    out = api.separate(y.sum(0), sample_rate=RATE)
    assert session.run.call_count == 2
    np.testing.assert_allclose(out, y, atol=1e-6)

    y = _pair(3 * WINDOW)
    y[:, WINDOW : 2 * WINDOW] = 0
    session.run.side_effect = [
        [y[:, at : at + WINDOW]] for at in [0, WINDOW // 2, 3 * WINDOW // 2, 2 * WINDOW]
    ]
    events = []
    with pytest.raises(PairSeparationError):
        api.separate(y.sum(0), sample_rate=RATE, progress=events.append)
    assert events and events[-1].fraction < 1


def test_callback_can_reenter_after_window_and_cannot_swap_input(engine):
    api, session = engine
    y, z = _pair(96000), _pair()
    x = y.sum(0)
    session.run.side_effect = [[y[:, :WINDOW]], [z[::-1]], [y[:, -WINDOW:]]]

    def notify(event):
        if event.fraction == 0.5:
            x.fill(0)
            # 另一个线程也必须能立即取得同一实例的推理锁。
            with ThreadPoolExecutor(max_workers=1) as pool:
                child = pool.submit(api.separate, z.sum(0), sample_rate=RATE)
                np.testing.assert_allclose(child.result(timeout=5), z[::-1], atol=1e-6)

    np.testing.assert_allclose(
        api.separate(x, sample_rate=RATE, progress=notify), y, atol=1e-6
    )
    assert session.run.call_count == 3


@pytest.mark.parametrize("fail_at", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("exc", [ValueError, StopIteration, OSError, KeyboardInterrupt])
def test_progress_errors_propagate_unchanged(engine, fail_at, exc):
    api, session = engine
    error = exc("abort")
    y = _pair(96000)
    session.run.return_value = [y[:, :WINDOW]]

    def notify(event):
        if event.fraction == fail_at:
            raise error

    with pytest.raises(exc) as info:
        api.separate(y.sum(0), sample_rate=RATE, progress=notify)
    assert info.value is error
    assert session.run.call_count == fail_at * 2
    api.separate(y.sum(0), sample_rate=RATE)


@pytest.mark.parametrize("when", ["before", "progress", "model", "terminal"])
def test_cancel_boundaries(engine, when):
    api, session = engine
    cancel = Event()
    y = _pair()
    fractions = []

    def report(event):
        fractions.append(event.fraction)
        if when == "progress" or (event.fraction == 1 and when == "terminal"):
            cancel.set()

    def infer(*args):
        if when == "model":
            cancel.set()
        return [y]

    session.run.side_effect = infer
    if when == "before":
        cancel.set()
    options = {"sample_rate": RATE, "progress": report, "cancel": cancel}
    if when == "terminal":
        api.separate(y.sum(0), **options)
        assert fractions == [0, 1]
    else:
        with pytest.raises(PipelineCancelledError):
            api.separate(y.sum(0), **options)
        assert fractions == ([] if when == "before" else [0])
    assert session.run.call_count == (when in ("model", "terminal"))
    api.separate(y.sum(0), sample_rate=RATE)


def test_waiting_for_session_can_cancel_without_releasing_owner(engine):
    api, session = engine
    y = _pair()
    entered, unlock, waiting, cancel = Event(), Event(), Event(), Event()

    def infer(*args):
        entered.set()
        assert unlock.wait(10)
        return [y]

    session.run.side_effect = infer
    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(api.separate, y.sum(0), sample_rate=RATE)
        try:
            assert entered.wait(5)
            queued = pool.submit(
                api.separate,
                y.sum(0),
                sample_rate=RATE,
                cancel=cancel,
                progress=lambda event: waiting.set(),
            )
            assert waiting.wait(5)
            cancel.set()
            with pytest.raises(PipelineCancelledError):
                queued.result(timeout=5)
            assert not owner.done() and session.run.call_count == 1
            assert not api._kernel._lock.acquire(blocking=False)
        finally:
            unlock.set()
        assert len(owner.result(timeout=5)) == 2
    api.separate(y.sum(0), sample_rate=RATE)
    assert session.run.call_count == 2


def test_failed_inference_or_missing_second_voice_never_reports_success(engine):
    api, session = engine
    y = _pair()
    x = y.sum(0)
    session.run.side_effect = [RuntimeError("ort"), [np.array([x, x * 0])], [y]]
    events = []
    for error in ModelError, PairSeparationError:
        with pytest.raises(error):
            api.separate(x, sample_rate=RATE, progress=events.append)
    api.separate(x, sample_rate=RATE, progress=events.append)
    assert [event.fraction for event in events] == [0.0, 0.0, 0.0, 1.0]
