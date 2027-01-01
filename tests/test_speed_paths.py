"""Regression checks for work elimination, not just shorter wall time."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import audio
from bvr.asr.clip_audio import sparse_windows
from bvr.asr.service import _windows
from bvr.cli import build_parser
from bvr.decomposer import DecompositionConfig
from bvr.semantic import SemanticAssessor, classify_probabilities


def test_shared_file_decode_preserves_both_float_views(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    data = rng.normal(0, 0.9, (12000, 2)).astype("float32")
    data[100, 0] = 2
    data[120, 0] = np.nan
    p = tmp_path / "x.wav"
    sf.write(p, data, 44100, subtype="FLOAT")
    old_master = audio.load_master_audio(p)
    old_analysis = audio.load_audio(p)
    calls = []
    orig = audio._read_file

    def read(path):
        calls.append(path)
        return orig(path)

    monkeypatch.setattr(audio, "_read_file", read)
    m, a = audio.load_audio_pair(p)
    assert calls == [p]
    np.testing.assert_array_equal(m.samples, old_master.samples)
    np.testing.assert_array_equal(a.samples, old_analysis.samples)
    assert a.clipping_ratio == old_analysis.clipping_ratio
    assert audio.levels_dbfs(a.samples) == (
        audio.rms_dbfs(a.samples),
        audio.peak_dbfs(a.samples),
    )


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000])
def test_sparse_asr_equals_full_file_at_boundaries_and_non_aligned_offsets(
    tmp_path, rate
):
    data = (
        np.random.default_rng(3).normal(0, 0.15, (rate * 11 + 31, 2)).astype("float32")
    )
    p = tmp_path / "s.wav"
    sf.write(p, data, rate, subtype="FLOAT")
    regions = [
        (-512, 250),
        (22123, 31031),
        (31827, 36013),
        (11 * 16000 - 2100, 13 * 16000),
    ]
    full = audio.load_audio(p)
    expected = list(_windows(full.samples, regions))
    got = sparse_windows(p, regions)
    assert got is not None
    chunks, duration = got
    assert duration == len(data) / rate
    assert [(s, s + len(y)) for s, y in chunks] == expected
    for (s, y), (_, e) in zip(chunks, expected, strict=True):
        np.testing.assert_array_equal(y, full.samples[s:e])
    assert sparse_windows(p, [(0, len(full.samples))]) is None


def test_sparse_long_span_preserves_quiet_cut(tmp_path):
    rate = 16000
    rng = np.random.default_rng(81)
    x = rng.normal(0, 0.02, 105 * rate).astype("float32")
    x[28 * rate : 28 * rate + 700] = 0
    p = tmp_path / "long.wav"
    sf.write(p, x, rate, subtype="FLOAT")
    regions = [(rate, 34 * rate)]
    blocks, _ = sparse_windows(p, regions)
    assert [(i, i + len(z)) for i, z in blocks] == list(_windows(x, regions))


@pytest.mark.parametrize("rate", [16000, 44100])
def test_sparse_near_limit_has_same_tail_as_full_read(tmp_path, rate):
    # 加前后 100 ms 留白后正好是 30.001 s；首个切点应避开最后 20 ms 的低谷。
    data = np.full(rate * 90, 0.2, np.float32)
    start = 0.123
    for seconds, level in ((28, 0.02), (29.98, 0)):
        lo = round((start + seconds) * rate)
        data[lo : lo + rate // 50] = level
    path = tmp_path / "near-limit.wav"
    sf.write(path, data, rate, subtype="FLOAT")
    regions = [(223 * 16, 30024 * 16)]
    blocks, _ = sparse_windows(path, regions)
    full = audio.load_audio(path).samples
    assert len(blocks) == 2 and len(blocks[-1][1]) >= 8000
    assert [(a, a + len(x)) for a, x in blocks] == list(_windows(full, regions))
    for a, x in blocks:
        np.testing.assert_array_equal(x, full[a : a + len(x)])


def test_speech_only_score_equals_original_without_event_sort(monkeypatch):
    sem = object.__new__(SemanticAssessor)
    for probs in (
        {},
        {"Music": 1},
        {" Speech ": 1.4, "Music": 0.9},
        {"Whispering": 0.4, "Speech": 0.3, "Room": 0.98},
    ):
        monkeypatch.setattr(sem, "probabilities", lambda *_, p=probs: p)
        assert (
            sem.speech_probability(np.ones(12))
            == classify_probabilities(probs).speech_probability
        )


def test_gpu_configuration_and_command(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    app = qt.QApplication.instance() or qt.QApplication([])
    assert app is not None
    from bvr.gui.settings import ConfigDialog, GuiConfig, load_config, save_config
    from bvr.gui.window import decompose_command

    dialog = ConfigDialog(GuiConfig())
    dialog.mps_check.setChecked(True)
    cfg = dialog.result_config()
    p = save_config(cfg, tmp_path / "preferences.json")
    assert load_config(p).mps
    args = decompose_command(Path("a"), Path("b"), "remix", mps=True)
    cmd = build_parser().parse_args(args[2:])
    assert cmd.separator_device == "mps"
    assert DecompositionConfig().separator_device == "cpu"
    with pytest.raises(ValueError, match="separator_device"):
        DecompositionConfig(separator_device="invalid")
    with pytest.raises(ValueError, match="SepFormer"):
        DecompositionConfig(
            separator_device="mps", enable_blind_speaker_separation=False
        )


def test_explicit_gpu_frontend_error_is_not_a_silent_downgrade():
    from types import SimpleNamespace

    from bvr import Decomposer
    from bvr.errors import BvrError

    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(separator_device="mps")
    engine._blind_separator = object()
    engine._conventional_progress = lambda *args: None

    def fail(*_):
        raise RuntimeError("test backend failure")

    engine._separate_initial_speakers = fail
    state = SimpleNamespace(
        mixture_scaled=np.ones(16000, "float32"),
        prefer_diarization_extraction=False,
        prototypes={},
        diarization_cluster_ids=set(),
        estimated_target=2,
        next_cluster_id=0,
    )
    with pytest.raises(BvrError, match="mps 推理失败"):
        engine._run_sepformer_frontends(state)


def test_silent_windows_do_not_enter_sepformer():
    from types import SimpleNamespace

    from bvr import Decomposer

    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig()
    engine.sample_rate = 16000
    engine._blind_separator = SimpleNamespace(
        separate=lambda *_: pytest.fail("silent segment entered model")
    )
    assert engine._separate_speakers_in_windows(np.zeros(17 * 16000, "float32")) == (
        [],
        0.0,
    )


def test_music_only_is_exact_dual_head_output():
    import os

    models = os.environ.get("BVR_REMIX_TEST_MODELS")
    if not models:
        pytest.skip("requires local BandIt weights")
    import torch

    from bvr.models.manifest import CINEMATIC_MODEL
    from bvr.separation.cinematic import CinematicSeparator

    model = CinematicSeparator(Path(models) / CINEMATIC_MODEL.filename)
    x = np.random.default_rng(3).normal(0, 0.01, 16000).astype("float32")
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        np.testing.assert_array_equal(model.music_only(x), model.separate(x)[1])
    finally:
        torch.set_num_threads(n)
