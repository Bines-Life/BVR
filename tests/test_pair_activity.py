"""固定两人模式可选的局部活动证据，和按人数聚类相互独立。"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import bvr.separation.pair_activity as mod
from bvr.adaptive_diarization import runtime
from bvr.models import (
    ERES2NET_BASE_MODEL,
    PYANNOTE_SEGMENTATION_MODEL,
    default_models_dir,
)
from bvr.separation.diarizer import SherpaDiarizer
from bvr.separation.pair_activity import PairActivity, valid_pair_activity

CLOCK = {
    "sample_rate": "16000",
    "window_size": "160000",
    "receptive_field_size": "991",
    "receptive_field_shift": "270",
    "num_speakers": "3",
    "num_classes": "7",
    "powerset_max_classes": "2",
}


@pytest.fixture
def setup_reader(tmp_path, monkeypatch):
    data = b"segmentation fixture"
    asset = replace(
        PYANNOTE_SEGMENTATION_MODEL,
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
    )
    monkeypatch.setattr(mod, "PYANNOTE_SEGMENTATION_MODEL", asset)
    forbidden = Mock(side_effect=AssertionError("unexpected embedding model"))
    monkeypatch.setattr(runtime, "_build_embedding_extractor", forbidden)
    backend = Mock()
    backend.get_inputs.return_value = [SimpleNamespace(name="x")]
    backend.get_outputs.return_value = [SimpleNamespace(name="y")]
    backend.get_modelmeta.return_value = SimpleNamespace(
        custom_metadata_map=CLOCK.copy()
    )
    scores = np.zeros((1, 589, 7), np.float32)
    scores[:, :, 4] = 1
    backend.run.return_value = [scores]
    create = Mock(return_value=backend)
    monkeypatch.setattr(runtime, "_create_onnx_session", create)
    path = tmp_path / "segment.onnx"
    path.write_bytes(data)
    monkeypatch.chdir(tmp_path)
    reader = PairActivity(Path(path.name), 2, "cpu")
    assert not create.called
    return reader, path, data, create, backend


def test_local_windows_are_lazy_bound_and_reusable(setup_reader, tmp_path, monkeypatch):
    reader, path, data, create, backend = setup_reader
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    (other / path.name).write_bytes(b"X" * len(data))
    x = np.linspace(-0.125, 0.12, 32000, dtype=np.float32)[::2]
    x.flags.writeable = False
    with ThreadPoolExecutor(4) as workers:
        results = list(workers.map(lambda i: reader.read([x], 16000), range(8)))
    create.assert_called_once_with(data, num_threads=2, provider="cpu")
    assert backend.run.call_count == 8
    assert not hasattr(reader._runtime, "_embedder")
    for reading in results:
        assert valid_pair_activity(reading, 1, len(x), 16000)
        labels, centers, hop = reading
        assert hop == 270 / 16000
        assert labels[:, :, :2].all() and not labels[:, :, 2].any()
        np.testing.assert_array_equal(centers, np.arange(155, 16000, 270))
    frame = backend.run.call_args.args[1]["x"][0, 0]
    np.testing.assert_array_equal(frame[16000:32000], x)
    assert not frame[:16000].any() and not frame[32000:].any()


@pytest.mark.parametrize("bad", ["missing", "short", "corrupt", "directory", "fifo"])
def test_unusable_local_model_can_be_repaired_without_loading_other_bytes(
    setup_reader, bad
):
    reader, path, data, create, _ = setup_reader
    path.unlink()
    if bad == "directory":
        path.mkdir()
    if bad == "short":
        path.write_bytes(data[1:])
    if bad == "corrupt":
        path.write_bytes(data[::-1])
    if bad == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("named pipes unavailable")
        os.mkfifo(path)
    signals = [np.zeros(16000, np.float32)]
    assert reader.read(signals, 0) is None
    create.assert_not_called()
    if path.is_dir():
        path.rmdir()
    elif path.exists():
        path.unlink()
    path.write_bytes(data)
    assert reader.read(signals, 0) is not None


@pytest.mark.parametrize(
    "problem", ["short", "long", "classes", "batch", "nan", "inf", "strings", "throw"]
)
def test_only_complete_finite_segmentation_scores_are_evidence(setup_reader, problem):
    reader, _, _, _, backend = setup_reader
    scores = np.zeros((1, 589, 7), np.float32)
    if problem == "short":
        scores = scores[:, :-1, :]
    if problem == "long":
        scores = np.zeros((1, 590, 7), np.float32)
    if problem == "batch":
        scores = np.tile(scores, (2, 1, 1))
    if problem == "classes":
        scores = scores[:, :, :6]
    if problem == "strings":
        scores = scores.astype("U1")
    if problem in ("nan", "inf"):
        scores[:, -1, 6] = float(problem)
    if problem == "throw":
        backend.run.side_effect = RuntimeError("inference failed")
    backend.run.return_value = [scores]
    assert reader.read([np.zeros(32000, np.float32)], 0) is None


@pytest.mark.parametrize(
    "field",
    [
        "window_size",
        "receptive_field_size",
        "receptive_field_shift",
        "sample_rate",
        "num_classes",
        "powerset_max_classes",
    ],
)
def test_local_model_metadata_must_match_pinned_clock(setup_reader, field):
    reader, _, _, _, backend = setup_reader
    backend.get_modelmeta.return_value.custom_metadata_map[field] = "1"
    assert reader.read([np.ones(12000, np.float32)], 0) is None
    backend.run.assert_not_called()


def test_invalid_local_inputs_never_load_models(setup_reader):
    reader, _, _, create, _ = setup_reader
    x = np.ones(12000, np.float32)
    for signals in [
        [],
        [x[:0]],
        [x, x[1:]],
        [x[:, None]],
        [x.astype("U1")],
        [None],
        [x * np.inf],
        [np.full(len(x), 1e300)],
    ]:
        assert reader.read(signals, 0) is None
    for offset in [-1, True, 0.0, 148001]:
        assert reader.read([x], offset) is None
    create.assert_not_called()


def test_incomplete_or_corrupt_activity_is_not_silence():
    centers = np.arange(495, 84000, 270)
    labels = np.zeros((2, len(centers), 3))
    hop = 270 / 16000

    def valid(x, c=centers, h=hop):
        return valid_pair_activity((x, c, h), 2, 84000, 0)

    assert valid(labels)
    assert not valid(labels, centers + 1)
    assert not valid(labels, centers.astype(float))
    assert not valid(labels[:, 1:], centers[1:])
    assert not valid(labels[:, :-1], centers[:-1])
    assert not valid(labels, centers, 0.017)
    assert not valid(labels, centers, np.nan)
    assert not valid(labels[:1])
    assert not valid(labels[:, :, :2])
    assert not valid(np.ones_like(labels))
    for v in (np.nan, -1, 0.5, 2):
        labels[1, 3, 0] = v
        assert not valid(labels)


@pytest.mark.integration
def test_fixed_pair_matches_automatic_frames_without_changing_native_process():
    root = default_models_dir()
    models = (
        root / PYANNOTE_SEGMENTATION_MODEL.filename,
        root / ERES2NET_BASE_MODEL.filename,
    )
    if os.getenv("BVR_RUN_INTEGRATION") != "1" or not all(m.is_file() for m in models):
        pytest.skip("requires local diarization weights")
    import soundfile as sf

    if not os.getenv("BVR_ASR_TEST_WAV"):
        pytest.skip("requires the pinned ASR fixture")
    x, sr = sf.read(os.environ["BVR_ASR_TEST_WAV"], dtype="float32")
    assert sr == 16000
    auto = SherpaDiarizer(*models)
    pair = SherpaDiarizer(*models, num_speakers=2)
    before = pair.process(x)
    assert pair.local_activity([x], 0) is None
    signals = [x, x[::-1], np.zeros_like(x)]
    for offset in (0, 16000):
        ref = auto.local_activity(signals, offset)
        actual = pair.pair_activity(signals, offset)
        assert valid_pair_activity(actual, 3, len(x), offset)
        for a, b in zip(ref, actual, strict=True):
            np.testing.assert_array_equal(a, b)
    assert pair.local_activity([x], 0) is None
    assert pair.process(x) == before
    assert auto.pair_activity(signals, 0) is None
    assert SherpaDiarizer(*models, num_speakers=1).pair_activity(signals, 0) is None
    assert (
        SherpaDiarizer(
            *models, num_speakers=2, speaker_count_mode="threshold"
        ).pair_activity(signals, 0)
        is None
    )


@pytest.mark.parametrize("failure", ["directory", "fstat", "fdopen"])
def test_unusable_file_does_not_leak_descriptors(setup_reader, monkeypatch, failure):
    reader, path, _, create, _ = setup_reader
    opened = []
    original_open = os.open
    if failure == "directory":
        path.unlink()
        path.mkdir()

    def record(*args, **kwargs):
        fd = original_open(*args, **kwargs)
        opened.append(fd)
        return fd

    with monkeypatch.context() as changes:
        changes.setattr(os, "open", record)
        if failure != "directory":
            changes.setattr(os, failure, Mock(side_effect=OSError("cannot read")))
        for _ in range(4):
            assert reader.read([np.zeros(16000, np.float32)], 0) is None
    if failure != "directory" or os.name == "posix":
        assert len(opened) == 4
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)
    create.assert_not_called()


@pytest.mark.parametrize(
    "problem", ["inputs", "outputs", "map", "null", "missing", "slots"]
)
def test_missing_session_information_never_enters_inference(setup_reader, problem):
    reader, _, _, _, backend = setup_reader
    meta = backend.get_modelmeta.return_value
    if problem == "inputs":
        backend.get_inputs.return_value = []
    if problem == "outputs":
        backend.get_outputs.return_value = []
    if problem == "map":
        meta.custom_metadata_map = None
    if problem == "null":
        meta.custom_metadata_map["window_size"] = None
    if problem == "missing":
        del meta.custom_metadata_map["sample_rate"]
    if problem == "slots":
        meta.custom_metadata_map["num_speakers"] = "1200"
    assert reader.read([np.ones(24000, np.float32)], 0) is None
    backend.run.assert_not_called()


def test_masked_arrays_cannot_hide_invalid_evidence(setup_reader):
    reader, _, _, create, backend = setup_reader
    x = np.zeros(16000, np.float32)
    x[500] = np.nan
    assert reader.read([np.ma.masked_invalid(x)], 0) is None
    create.assert_not_called()
    scores = backend.run.return_value[0]
    scores[0, 5, 4] = np.nan
    backend.run.return_value = [np.ma.masked_invalid(scores)]
    assert reader.read([np.zeros_like(x)], 0) is None
    centers = np.arange(495, 16000, 270)
    labels = np.zeros((1, len(centers), 3))
    hop = 270 / 16000
    assert not valid_pair_activity((labels, np.ma.array(centers), hop), 1, len(x), 0)
    labels[0, 11, 0] = np.nan
    invalid = np.ma.masked_invalid(labels)
    assert not valid_pair_activity((invalid, centers, hop), 1, len(x), 0)
