"""Score the exported unknown-count tracks, including the sound that should stay unassigned."""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.evaluation.separation import permutation_metrics, si_sdr


def _case(name):
    root = os.environ.get("BVR_BAND_FIXTURES")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip(
            "requires the public band_intruders fixtures and local separation models"
        )
    case = Path(root) / name
    mix, rate = sf.read(case / "mix.wav", dtype="float32")
    assert rate == 16000
    refs = [sf.read(p, dtype="float32")[0] for p in sorted(case.glob("speech_*.wav"))]
    return mix, refs


def _engine():
    return Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    )


@pytest.mark.integration
@pytest.mark.parametrize("name", ["focus-clean", "merged"])
def test_recovers_three_and_preserves_the_already_isolated_track(tmp_path, name):
    mix, refs = _case(name)
    engine = _engine()
    witness = engine._wideband
    assert witness is not None and witness.available
    engine._wideband = None
    old = engine.decompose((mix, 16000), tmp_path / "old")
    engine._wideband = witness
    new = engine.decompose((mix, 16000), tmp_path / "new")
    assert new.metadata["separation_route"] == "mono:verified_wideband"
    files = [
        [tmp_path / side / t.file for t in proj.tracks if t.kind is TrackKind.SPEECH]
        for side, proj in (("old", old), ("new", new))
    ]
    assert len(files[0]) == (2 if name == "merged" else 1)
    assert len(files[1]) == 3
    est = [sf.read(p, dtype="float32")[0] for p in files[1]]
    order = permutation_metrics(mix, est, refs, compute_audio_metrics=False)[-1]
    assert min(si_sdr(est[i], ref) for i, ref in zip(order, refs, strict=True)) > 10
    assert files[0][0].name == files[1][0].name
    assert files[0][0].read_bytes() == files[1][0].read_bytes()
    if name == "merged":
        assert files[0][1].name == files[1][1].name
        assert files[0][1].read_bytes() != files[1][1].read_bytes()


@pytest.mark.integration
def test_does_not_assign_unexplained_fourth_reader_to_the_three_known_voices(tmp_path):
    mix, refs = _case("focus-extra-reader")
    timeline = _engine().decompose((mix, 16000), tmp_path)
    tracks = [t for t in timeline.tracks if t.kind is not TrackKind.MASTER]
    waves = np.stack([sf.read(tmp_path / t.file, dtype="float32")[0] for t in tracks])
    gains = np.linalg.lstsq(np.stack(refs).T.astype(float), waves.T, rcond=None)[0][-1]
    spoken = [i for i, t in enumerate(tracks) if t.kind is TrackKind.SPEECH]
    if len(spoken) == 4:
        order = permutation_metrics(
            mix, list(waves[spoken]), refs, compute_audio_metrics=False
        )[-1]
        owner = spoken[order[-1]]
        assert si_sdr(waves[owner], refs[-1]) >= 8
    else:
        owner = next(i for i, t in enumerate(tracks) if t.kind is TrackKind.BACKGROUND)
    assert gains[owner] > 0.85
    assert max((abs(gains[i]) for i in spoken if i != owner), default=0) < 0.12
