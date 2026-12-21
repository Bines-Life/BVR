"""Check waveform quality, not just the number of tracks on speech over music."""

import os
from pathlib import Path

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.audio import load_audio
from bvr.evaluation.separation import permutation_metrics, si_sdr


@pytest.mark.integration
@pytest.mark.parametrize("mono,minimum_sdr", [(True, 10.0), (False, 18.0)])
def test_two_voices_over_music_without_count_hint(tmp_path, mono, minimum_sdr):
    root = os.environ.get("BVR_STEREO_TEST_SOURCES")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip(
            "requires the public sources from benchmarks/stereo_sources.py and SepFormer"
        )
    rate = 16000

    def clip(name, start, level):
        x = load_audio(Path(root) / name).samples[start * rate : (start + 10) * rate]
        return x[: 5 * rate] * (level / np.sqrt(np.mean(x * x)))

    a = clip("198-209-0000.ogg", 0, 0.065)
    b = clip("3436-172162-0000.ogg", 0, 0.05)
    m = clip("147793__setuniman__sweet-waltz-0i-22mi.ogg", 5, 0.032)
    mix = np.column_stack((1.7 * a + 0.5 * b + m, 0.3 * a + 1.5 * b + m))
    gain = min(1.0, 0.85 / abs(mix).max())
    mid = gain * mix.mean(axis=1, dtype=np.float64).astype("float32")
    project = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    ).decompose((mid if mono else gain * mix, rate), tmp_path)

    def stems(kind):
        return [
            load_audio(tmp_path / t.file).samples
            for t in project.tracks
            if t.kind is kind
        ]

    speech = stems(TrackKind.SPEECH)
    assert project.metadata["speaker_count_estimated"] and len(speech) == 2
    assert project.metadata["separation_route"] == "music_first:verified_overlap"
    assert bool(project.metadata["music_first_spatial_overlap_intervals"]) != mono
    _, _, _, _, _, order = permutation_metrics(
        mid, speech, [a, b], compute_audio_metrics=False
    )
    assert (
        min(si_sdr(speech[i], ref) for i, ref in zip(order, (a, b), strict=True))
        > minimum_sdr
    )
    (bg,) = stems(TrackKind.BACKGROUND)
    (music,) = stems(TrackKind.MUSIC)
    assert min(si_sdr(bg, m), si_sdr(music, m)) > (4 if mono else 7)
    assert np.linalg.norm(sum(speech) + bg - mid) / np.linalg.norm(mid) < 0.005
