"""用可控的模型替身测试底噪门控、相位保护、分块和离线降级。"""

from types import SimpleNamespace

import numpy as np
import pytest

from bvr import DecompositionConfig
from bvr.decomposer import noise_reduction as noise
from bvr.decomposer.context import _DecomposerContext
from bvr.errors import ModelError
from bvr.evaluation.separation import si_sdr


def engine(single="all"):
    ctx = _DecomposerContext()
    ctx.config = DecompositionConfig(auto_download=False, single=single)
    ctx.models = SimpleNamespace(campplus=None)
    ctx._segmenter = SimpleNamespace(segments=lambda *_: [object()])
    return ctx


def test_quiet_and_transient_controls_do_not_load_a_model(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("clean input must not initialize GTCRN")

    monkeypatch.setattr(noise, "_load_denoiser", unexpected)
    t = np.arange(32033) / 16000
    tone = np.sin(2 * np.pi * t * 250) * 0.1
    impulse = np.zeros_like(t)
    impulse[13500] = 0.8
    # 间歇发声包含多个谐波及其延迟的反射，不能按“有底噪”处理。
    syllables = (tone + np.sin(2 * np.pi * t * 782) * 0.1) * (t % 0.4 < 0.21)
    echo = syllables + 0.3 * np.roll(syllables, 1350)
    for x in [t[:0], t[:400], np.zeros_like(t), impulse, tone, echo]:
        assert noise.reduce_background(engine(), x.astype("float32")) is None
    for mode in ("vocal", "remix"):
        assert (
            noise.reduce_background(
                engine(mode), np.random.default_rng(0).normal(size=len(t))
            )
            is None
        )


@pytest.mark.parametrize("mode", ["speech", "all"])
def test_noise_mask_protects_concurrent_voice_and_keeps_original_phase(mode):
    ctx = engine(mode)
    t = np.arange(48031) / 16000
    a = 0.1 * np.sin(2 * np.pi * 340 * t) * (t % 0.5 > 0.1)
    b = 0.08 * np.sin(2 * np.pi * 1140 * t) * (t % 0.3 < 0.16)
    bed = np.random.default_rng(21).normal(0, 0.04, size=t.shape)
    mix = (a + b + bed).astype("float32")
    original = mix.copy()
    # 增强模型误删同时发声的第二人，并且截断尾帧。
    ctx._background_denoiser = SimpleNamespace(
        denoise=lambda x, rate: np.pad(a.astype("float32"), (8000, 900))
    )
    result = noise.reduce_background(ctx, mix)
    assert result is not None
    np.testing.assert_array_equal(original, mix)
    assert result.shape == mix.shape and result.dtype == mix.dtype
    assert si_sdr(result, a + b) > si_sdr(mix, a + b) + 6
    gain = np.linalg.lstsq(np.stack([a, b, bed], axis=1), result, rcond=None)[0]
    assert min(gain[:2]) > 0.90 and gain[2] < 0.25
    np.testing.assert_allclose(result + (mix - result), mix, atol=3e-8)


def test_model_unavailable_or_unverified_output_is_a_noop(tmp_path, monkeypatch):
    ctx = engine()
    ctx.models.campplus = tmp_path / "model.onnx"
    samples = np.random.default_rng(0).normal(0, 0.1, 30000).astype("float32")
    calls = []

    def unavailable(root, **kwargs):
        calls.append((root, kwargs["download"]))
        raise ModelError("offline")

    monkeypatch.setattr(noise, "ensure_models", unavailable)
    assert noise.reduce_background(ctx, samples) is None
    assert calls == [(tmp_path, False)]
    for denoise in (
        lambda x, rate: x[:100],
        lambda x, rate: x * np.nan,
        lambda x, rate: x,
    ):
        ctx._background_denoiser = SimpleNamespace(denoise=denoise)
        assert noise.reduce_background(ctx, samples) is None
    ctx._segmenter = SimpleNamespace(segments=lambda *_: [])
    ctx._background_denoiser = SimpleNamespace(denoise=lambda x, rate: x / 2)
    assert noise.reduce_background(ctx, samples) is None


def test_block_edits_crossfade_and_fail_atomically(monkeypatch):
    ctx = engine()
    blocks = []
    samples = np.ones(320013, dtype="float32")

    def fake_block(ctx, x):
        blocks.append(len(x))
        return x * 0.5 if len(blocks) < 3 else None

    monkeypatch.setattr(noise, "_reduce_block", fake_block)
    result = noise.reduce_background(ctx, samples)
    assert len(blocks) == 3 and max(blocks) < 9 * 16000
    assert result is not None
    np.testing.assert_allclose(result[: len(samples) // 2], 0.5, atol=1e-7)
    np.testing.assert_array_equal(result[-16000:], 1)
    assert np.max(np.abs(np.diff(result))) < 0.001

    def fail_second(ctx, x):
        if x[0] == 2:
            raise RuntimeError("unavailable")
        return x * 0.5

    monkeypatch.setattr(noise, "_reduce_block", fail_second)
    samples[len(samples) // 4 :] = 2
    before = samples.copy()
    assert noise.reduce_background(ctx, samples) is None
    np.testing.assert_array_equal(samples, before)


def test_refinement_never_fills_silent_intervals_or_assigns_a_missing_voice():
    ctx = engine()
    t = np.arange(48000) / 16000
    a = (0.10 * np.sin(2 * np.pi * 420 * t) * (t < 1)).astype("float32")
    b = (0.12 * np.sin(2 * np.pi * 970 * t) * (t > 2)).astype("float32")
    tracks = [
        SimpleNamespace(
            audio=z,
            clips=((i, i + 1, 0.99),),
            speaker_id=None,
            identity_ambiguous=False,
        )
        for z, i in [(a, 0), (b, 2)]
    ]
    extra = ((t > 1) & (t < 2)) * np.sin(2 * np.pi * 280 * t)
    assert not noise.refine_noisy_stems(ctx, a + b + extra, tracks)
    assert tracks[0].audio is a and tracks[1].audio is b
    cleaned = (1.15 * (a + b) + 0.01 * extra).astype("float32")
    assert noise.refine_noisy_stems(ctx, cleaned, tracks)
    assert not np.any(tracks[0].audio[16000:])
    assert not np.any(tracks[1].audio[:32000])
    assert np.linalg.norm(cleaned - tracks[0].audio - tracks[1].audio) < np.linalg.norm(
        cleaned - a - b
    )


def test_overlap_uses_original_and_never_reuses_the_previous_enhanced_mix(monkeypatch):
    from dataclasses import replace

    from bvr import Decomposer
    from bvr.decomposer import speech_routing

    ctx = object.__new__(Decomposer)
    ctx.config = DecompositionConfig(auto_download=False, identity_review="off")
    ctx._progress_update = lambda *_: None
    ctx._extract_music_first_speech_tracks = lambda x: None
    calls = []
    ctx._extract_conventional_speech_tracks = lambda x: (calls.append(x) or [], x, [])
    original = np.random.default_rng(3).normal(size=32000).astype("float32")
    clean = original / 2
    monkeypatch.setattr(speech_routing, "reduce_background", lambda *_: clean)
    ctx._extract_speech_tracks(original)
    assert calls[0] is original and ctx._pending_speech_bus is clean

    def unexpected(*args):
        pytest.fail("enhancement cannot be applied on this path")

    monkeypatch.setattr(speech_routing, "reduce_background", unexpected)
    ctx._extract_speech_tracks(np.tile(original, 6))
    assert ctx._pending_speech_bus is None
    ctx.config = replace(ctx.config, enable_background_reduction=False)
    ctx._extract_speech_tracks(original)
    assert len(calls) == 3 and ctx._pending_speech_bus is None
