"""分轨配置在模型加载和写出项目之前验证 SDK 标量。"""

import json
import os
from dataclasses import asdict, fields, replace
from fractions import Fraction
from pathlib import Path
from typing import get_type_hints
from unittest.mock import Mock, patch

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.cli import build_parser
from bvr.errors import BvrError
from bvr.gui.commands import decompose_command


class _TruthTrap:
    def __bool__(self) -> bool:
        raise AssertionError("不应调用宿主对象的真值转换")


def test_validate_every_switch_before_automatic_speech_mode_overrides():
    bad_values = (
        "False",
        0,
        1,
        None,
        np.int8(1),
        np.array(False),
        Mock(spec=bool),
        _TruthTrap(),
    )
    for key, kind in get_type_hints(DecompositionConfig).items():
        if kind is bool:
            for bad in bad_values:
                with pytest.raises(TypeError, match=key):
                    DecompositionConfig(single="speech", **{key: bad})


def test_masked_speaker_count_cannot_force_a_separation_mode():
    with pytest.raises(ValueError, match="num_speakers"):
        DecompositionConfig(num_speakers=np.ma.array(2, mask=True))
    assert DecompositionConfig(num_speakers=np.ma.array(2)).num_speakers == 2


@pytest.mark.parametrize("key", ["overwrite", "auto_download"])
def test_mistyped_permission_never_touches_models_or_existing_files(key, tmp_path):
    existing = tmp_path / "project"
    existing.mkdir()
    master = existing / "master.wav"
    master.write_bytes(b"old recording")
    config = DecompositionConfig(auto_download=False)
    with patch("bvr.decomposer.service.ensure_models") as ensure:
        with pytest.raises(TypeError, match=key):
            Decomposer(
                replace(config, **{key: "False"}), models_dir=tmp_path / "models"
            ).decompose((np.zeros(16000), 16000), existing)
        ensure.assert_not_called()
    assert master.read_bytes() == b"old recording"
    assert not (tmp_path / "models").exists()


@pytest.mark.parametrize("kind", [int, float])
def test_invalid_numbers_rejected_before_arithmetic(kind):
    invalid = [True, np.bool_(False), "1", float("nan"), float("inf"), -float("inf")]
    if kind is int:
        invalid.extend([1.5, 1.0, np.uint64(2**31)])
    else:
        invalid.extend([np.timedelta64(3, "ns"), 10**400])
    for name, expected in get_type_hints(DecompositionConfig).items():
        if expected is kind:
            for bad in invalid:
                with pytest.raises(ValueError, match=name):
                    DecompositionConfig(**{name: bad})


@pytest.mark.parametrize(
    "name,bad",
    [
        ("min_duration_on", 0),
        ("min_duration_on", 1.0e-50),
        ("min_duration_off", -0.1),
        ("min_duration_off", 1e40),
        ("fade_ms", -1),
        ("fade_ms", 1e308),
        ("reference_seconds", 1e308),
        ("min_speaker_track_seconds", 1e308),
        ("min_event_track_seconds", 1e308),
        ("single", ["speech"]),
        ("identity_review", None),
        ("provider", "  "),
    ],
)
def test_invalid_native_values_are_named(name, bad):
    with pytest.raises(ValueError, match=name):
        DecompositionConfig(**{name: bad})


def test_numpy_scalars_are_native_and_serializable():
    expected = DecompositionConfig(
        auto_download=False,
        overwrite=True,
        num_speakers=-1,
        min_duration_off=0,
        fade_ms=0,
        min_track_rms_dbfs=-90,
        min_event_track_seconds=Fraction(1, 4),
        event_threshold=0,
    )
    scalars = {bool: np.bool_, int: np.int32, float: np.float64, str: np.str_}
    types = get_type_hints(DecompositionConfig)
    options = {}
    for field in fields(DecompositionConfig):
        assert type(field.default) is types[field.name]
        options[field.name] = scalars[types[field.name]](getattr(expected, field.name))
    config = DecompositionConfig(**options)
    assert all(type(getattr(config, k)) is kind for k, kind in types.items())
    assert (
        config
        == expected
        == DecompositionConfig(**json.loads(json.dumps(asdict(config))))
    )
    assert replace(config, overwrite=np.bool_(False)).overwrite is False
    assert replace(config, num_speakers=np.int64(2)).num_speakers == 2


def test_speech_mode_retains_disabled_tagger_options():
    config = DecompositionConfig(
        single="speech",
        event_window_seconds=np.float32(0.01),
        event_hop_seconds=np.float32(0.005),
    )
    assert config.event_window_seconds == float(np.float32(0.01))
    assert not config.enable_event_tracks and not config.enable_music_separation


@pytest.mark.parametrize("mode", ["all", "speech", "remix", "vocal"])
def test_gui_and_cli_generate_valid_switches(mode):
    args = decompose_command(Path("recording.wav"), Path("project"), mode)
    ns = build_parser().parse_args([*args[2:], "--offline", "--json"])
    with patch("bvr.cli.decompose.Decomposer") as create:
        create.return_value.decompose.return_value.to_dict.return_value = {}
        assert ns.func(ns) == 0
    cfg = create.call_args.args[0]
    assert cfg == DecompositionConfig(single=mode, auto_download=False)


@pytest.mark.integration
def test_valid_numpy_switches_preserve_real_waveforms_and_overwrite_contract(tmp_path):
    wav = os.getenv("BVR_ASR_TEST_WAV")
    if os.getenv("BVR_RUN_INTEGRATION") != "1" or not wav:
        pytest.skip("requires local models and a speech recording")
    config = DecompositionConfig(
        auto_download=False, single="speech", enable_blind_speaker_separation=False
    )
    target = tmp_path / "project"
    project = Decomposer(config).decompose(wav, target)
    files = {t.file: (target / t.file).read_bytes() for t in project.tracks}
    assert len(files) >= 3
    typed = replace(
        config,
        auto_download=np.bool_(False),
        overwrite=np.bool_(False),
        num_threads=np.int64(config.num_threads),
        fade_ms=np.float32(config.fade_ms),
    )
    with pytest.raises(BvrError, match="overwrite"):
        Decomposer(typed).decompose(wav, target)
    updated = Decomposer(replace(typed, overwrite=np.bool_(True))).decompose(
        wav, target
    )
    assert files == {t.file: (target / t.file).read_bytes() for t in updated.tracks}
