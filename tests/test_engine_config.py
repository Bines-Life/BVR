"""声纹、门控和注册配置的原生边界与旧库兼容性。"""

import json
import os
from dataclasses import asdict, fields, replace
from typing import get_type_hints
from unittest.mock import Mock, patch

import numpy as np
import pytest
import soundfile as sf

from bvr import EngineConfig, VoiceprintEngine
from bvr.audio import normalize_level
from bvr.config import SPEAKER_MODEL_MATCH_THRESHOLDS, DenoiseMode
from bvr.embedding import extract_windows
from bvr.errors import EnrollmentError


def test_permission_and_quality_switches_are_checked_without_model_or_gallery_io(
    tmp_path,
):
    gallery = tmp_path / "voices.sqlite3"
    with patch("bvr.engine.runtime.ensure_models") as ensure:
        for name, kind in get_type_hints(EngineConfig).items():
            if kind is not bool:
                continue
            for bad in (
                None,
                "False",
                0,
                1,
                np.int8(1),
                np.array(False),
                Mock(spec=bool),
            ):
                with pytest.raises(TypeError, match=name):
                    VoiceprintEngine(
                        EngineConfig(**{name: bad}),
                        gallery_path=gallery,
                        models_dir=tmp_path,
                    )
        for bad in (np.nan, np.inf, "0", np.bool_(False)):
            with pytest.raises(ValueError, match="min_enrollment_seconds"):
                VoiceprintEngine(
                    EngineConfig(min_enrollment_seconds=bad), gallery_path=gallery
                )
        ensure.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key", ["min_speech_ms", "min_silence_ms", "sample_rate"])
def test_integer_settings_reject_missing_values_but_keep_valid_scalars(key):
    number = getattr(EngineConfig(), key)
    for invalid in (
        np.ma.masked,
        np.ma.array(number, mask=True),
        np.ma.array([number]),
        np.ma.array(float(number), mask=False),
        np.ma.array((number, 0), dtype=[("a", "i4"), ("b", "i4")], mask=True),
    ):
        with pytest.raises(ValueError, match=key):
            EngineConfig(**{key: invalid})
    for valid in (
        np.array(number),
        np.ma.array(number),
        np.ma.array(number, mask=False),
    ):
        result = getattr(EngineConfig(**{key: valid}), key)
        assert type(result) is int and result == number


def test_integer_real_and_optional_fields_reject_non_numeric_values():
    common = (
        True,
        np.bool_(True),
        np.timedelta64(3, "ns"),
        "1",
        np.nan,
        np.inf,
        -np.inf,
    )
    for key, kind in get_type_hints(EngineConfig).items():
        if kind not in (int, float, float | None):
            continue
        extra = (1.5, 1.0) if kind is int else (10**400,)
        for value in common + extra:
            with pytest.raises(ValueError, match=key):
                EngineConfig(**{key: value})


@pytest.mark.parametrize(
    "key,invalid",
    [
        ("vad_threshold", (0, 0.01, 0.0100000001, np.nextafter(1.0, 0.0), 1)),
        ("min_speech_ms", (0, -1, 134217727, 10**400)),
        ("min_silence_ms", (0, -1, 134217727, 10**400)),
        ("num_threads", (0, np.uint64(2**31))),
        ("embedding_hop_seconds", (1e-320, 1e-8, 0.5 / 16000)),
        ("embedding_window_seconds", (2**31 / 16000, 1e308)),
        ("max_audio_seconds", (1e308,)),
        ("full_context_max_seconds", (1e308,)),
        ("min_enrollment_seconds", (1e308,)),
        ("peak_ceiling_dbfs", (1e6, -1e6)),
        ("target_rms_dbfs", (600, -900)),
        ("denoise_mode", (None, 1)),
        ("embedding_model", (["campplus"],)),
    ],
)
def test_bad_native_settings_report_the_field(key, invalid):
    for value in invalid:
        with pytest.raises(ValueError, match=key):
            EngineConfig(**{key: value})


def test_valid_native_edges_and_one_sample_hop_do_not_round_settings():
    hop = np.nextafter(0.5 / 16000, 1.0)
    cfg = EngineConfig(
        vad_threshold=np.float32(0.010000002),
        min_speech_ms=np.uint32(134217726),
        min_silence_ms=np.int32(134217726),
        embedding_window_seconds=1,
        embedding_hop_seconds=hop,
    )
    assert cfg.embedding_hop_seconds == hop
    assert type(cfg.min_speech_ms) is int
    embedder = Mock()
    windows = extract_windows(embedder, np.zeros(16_002), cfg)
    assert [w.start_sample for w in windows] == [0, 1, 2]


def test_long_real_windows_do_not_license_unbounded_padding():
    config = EngineConfig(embedding_window_seconds=61, full_context_max_seconds=61)
    embedder = Mock()
    actual = np.zeros(61 * 16000, dtype=np.float32)
    with patch("bvr.embedding.np.pad", side_effect=AssertionError("unexpected pad")):
        (window,) = extract_windows(embedder, actual, config)
        assert window.end_sample == window.padded_end_sample == len(actual)
        huge = replace(
            config, embedding_window_seconds=86400, full_context_max_seconds=86400
        )
        with pytest.raises(ValueError, match="embedding_window_seconds"):
            extract_windows(embedder, actual[:16000], huge)
    embedder.embed.assert_called_once()


@pytest.mark.parametrize("target,ceiling", [(-700, -650), (-20, 0), (590, 700)])
def test_valid_gain_settings_leave_weak_non_silent_pcm_finite(target, ceiling):
    cfg = EngineConfig(
        min_peak_dbfs=-1000, target_rms_dbfs=target, peak_ceiling_dbfs=ceiling
    )
    quiet = np.array([1.1e-9, -1.1e-9] * 160, dtype="f4")
    with np.errstate(all="raise"):
        samples = normalize_level(
            quiet,
            target_rms_dbfs=cfg.target_rms_dbfs,
            peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
        )
    assert np.isfinite(samples).all() and np.count_nonzero(samples) == len(quiet)


@pytest.mark.parametrize("model", SPEAKER_MODEL_MATCH_THRESHOLDS)
def test_native_values_keep_default_threshold_and_embedding_recipe(model):
    plain = EngineConfig(embedding_model=model)
    scalars = {bool: np.bool_, int: np.int32, float: np.float64, str: np.str_}
    options = {
        f.name: scalars[type(f.default)](f.default)
        for f in fields(EngineConfig)
        if type(f.default) in scalars
    }
    options["embedding_model"] = np.str_(model)
    options["denoise_mode"] = "auto"
    config = EngineConfig(**options)
    assert config == plain
    assert config.denoise_mode is DenoiseMode.AUTO
    assert config.match_threshold == SPEAKER_MODEL_MATCH_THRESHOLDS[model]
    assert all(type(getattr(config, k)) is type(getattr(plain, k)) for k in options)
    expected = ":w2.000:h1.000:rms-20.0:peak-1.0:ctx60.0:cr0.40"
    expected += ":rr0.15:rs0.60:agg3" if model == "wespeaker_en_r34_lm" else ":agg2"
    assert config.embedding_recipe_suffix == expected + ":gated-enhancement"
    assert replace(config, legacy_raw_context=True).embedding_recipe_suffix == expected
    assert EngineConfig(**json.loads(json.dumps(asdict(config)))) == config


@pytest.mark.integration
def test_real_enrollment_duration_and_numpy_options(tmp_path):
    wav = os.getenv("BVR_ASR_TEST_WAV")
    if os.getenv("BVR_RUN_INTEGRATION") != "1" or not wav:
        pytest.skip("requires local speaker models and the ASR speech fixture")
    pcm, rate = sf.read(wav, dtype="float32")
    path = tmp_path / "speakers.db"
    cfg = EngineConfig(auto_download=False)
    engine = VoiceprintEngine(cfg, gallery_path=path)
    with pytest.raises(EnrollmentError, match="3.00"):
        engine.enroll("owner", (pcm[11200:40800], rate))
    assert not path.exists()
    engine.enroll("owner", (pcm, rate))
    expected = engine.identify(wav)
    assert expected.speaker_id == "owner"
    typed = replace(
        cfg,
        auto_download=np.bool_(False),
        top_k=np.uint32(5),
        match_threshold=np.int16(-1),
    )
    replay = VoiceprintEngine(typed, gallery_path=path)
    assert replay.identify(wav) == expected
