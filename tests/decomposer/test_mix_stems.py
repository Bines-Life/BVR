"""Regression checks for additive stems, independent music ownership and legacy playback."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig
from bvr.cli import build_parser
from bvr.decomposer.mix_stems import allocate_music, remix_tracks
from bvr.decomposer.types import _RenderedTrack
from bvr.errors import ModelError
from bvr.gui.session import load_session
from bvr.timeline import RenderMode, TrackKind


def test_short_and_multiwindow_identity():
    rng = np.random.default_rng(10)
    for n in (0, 37, 10_333):
        x = rng.normal(0, 0.13, n).astype("float32")
        calls = []

        def identity(w, calls=calls):
            calls.append(len(w))
            return w

        y = allocate_music(x, x, 1000, identity)
        np.testing.assert_allclose(y, x, atol=2e-6)
        assert not calls or max(calls) <= 8000
        if n > 8000:
            assert len(calls) > 1


def test_no_new_signal_or_phase_reversed_duplication():
    x = np.random.default_rng(4).normal(0, 0.1, 4800).astype("float32")
    z = np.zeros_like(x)
    assert not allocate_music(x, z, 16000, lambda w: w).any()
    assert not allocate_music(x, x, 16000, lambda w: -w).any()
    with pytest.raises(ModelError):
        allocate_music(x, x, 16000, lambda w: w * np.nan)
    with pytest.raises(ValueError):
        allocate_music(x, x[:-1], 16000, lambda w: w)


def test_region_not_exported_as_isolated_music():
    x = np.ones(512, np.float32)

    def view(k):
        return _RenderedTrack(k.value, k, k.value, x, RenderMode.REGION_SLICE, ())

    tracks, warnings = remix_tracks(
        [
            view(k)
            for k in (TrackKind.MUSIC, TrackKind.MUSIC_VOCALS, TrackKind.ENVIRONMENT)
        ],
        x,
        16000,
        lambda _: pytest.fail("no music candidate"),
    )
    assert [t.kind for t in tracks] == [TrackKind.BACKGROUND]
    assert len(warnings) == 2
    assert (
        build_parser()
        .parse_args(["decompose", "a", "--out", "p", "--single", "remix"])
        .single
        == "remix"
    )
    with pytest.raises(ValueError, match="remix"):
        DecompositionConfig(single="remix", enable_music_separation=False)


def test_remix_monitor_preserves_float_headroom_and_can_mute_just_music(
    tmp_path, monkeypatch
):
    sd = pytest.importorskip("sounddevice")
    from bvr.gui.playback import Monitor

    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda **_: {"default_samplerate": 16000, "max_output_channels": 1},
    )
    tracks = []
    for name, value in [
        ("master", 0.2),
        ("music", 1.3),
        ("background", -1.1),
        ("environment", 0.8),
    ]:
        sf.write(
            tmp_path / (name + ".wav"),
            np.full(1024, value, np.float32),
            16000,
            subtype="FLOAT",
        )
        tracks.append({"track_id": name, "file": name + ".wav", "kind": name})
    (tmp_path / "timeline.json").write_text(
        json.dumps(
            {
                "schema_version": "bvr.timeline.v1",
                "metadata": {"remix_track_ids": ["music", "background"]},
                "tracks": tracks,
            }
        )
    )
    m = Monitor()
    m.load(load_session(tmp_path, 16000).lanes)
    m.solo = None
    assert m.muted == {3}
    out = np.zeros((8, 1), np.float32)
    m.render(out)
    np.testing.assert_allclose(out, 0.2, atol=2e-7)
    m.mute(1, True)
    m.render(out)
    np.testing.assert_allclose(out, -1)  # limit only at device output


@pytest.mark.integration
def test_real_music_noise_remix_at_original_stereo_rate(tmp_path):
    models = os.environ.get("BVR_REMIX_TEST_MODELS")
    src = os.environ.get("BVR_MANDARIN_SOUNDTRACK_SOURCES")
    if not models or not src:
        pytest.skip("requires BandIt weights and the MIR-1K test source")
    import torch
    from scipy.signal import resample_poly

    from bvr.evaluation.separation import si_sdr

    torch.set_num_threads(2)
    raw, sr = sf.read(Path(src) / "abjones_1_01.wav", dtype="float32")
    assert sr == 16000
    music = resample_poly(raw[: 5 * sr, 0], 3, 1) * 0.5
    t = np.arange(len(music)) / 48000
    rng = np.random.default_rng(8821)
    env = (
        0.015 * rng.normal(size=len(t)) + 0.018 * np.sin(2 * np.pi * 10500 * t) + 0.017
    )
    side = 0.01 * np.sin(2 * np.pi * 1300 * t)
    mid = music + env
    x = np.stack([mid + side, mid - side], axis=1).astype("float32")
    eng = Decomposer(
        DecompositionConfig(single="remix", auto_download=False), models_dir=models
    )
    project = eng.decompose((x, 48000), tmp_path / "out")
    tracks = {tr.track_id: tr for tr in project.tracks}

    def read(k):
        return sf.read(tmp_path / "out" / tracks[k].file, dtype="float64")[0]

    ids = project.metadata["remix_track_ids"]
    assert set(ids) == {"music", "background"}
    np.testing.assert_allclose(
        sum(read(k) for k in ids), read("master").mean(axis=1), atol=4e-7
    )
    assert si_sdr(read("music"), music) > si_sdr(mid, music)
    assert si_sdr(read("background"), env) > si_sdr(mid, env)
