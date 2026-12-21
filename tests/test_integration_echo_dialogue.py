"""Compare rendered speakers with ground truth without telling the model the count."""

import os
from pathlib import Path

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.audio import load_audio
from bvr.evaluation.separation import permutation_metrics, si_sdr

RATE = 16000


@pytest.mark.integration
@pytest.mark.parametrize(
    "scene,floors",
    [("one-reflected", [25]), ("two-reflected", [9, 8]), ("three-short", [14, 10, 14])],
)
def test_short_and_reflected_people_are_separate_waveforms(tmp_path, scene, floors):
    root = os.environ.get("BVR_STEREO_TEST_SOURCES")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip("requires public speech fixtures and both real separation models")

    def voice(name, level):
        f = Path(root) / name
        if not f.is_file():
            pytest.skip("fetch benchmarks/stereo_sources.py --mono-holdout")
        x = load_audio(f).samples[: 10 * RATE]
        return x * (level / np.sqrt(np.mean(x * x)))

    if scene == "three-short":
        refs = [
            np.pad(voice(k, g), (round(t * RATE), 0))
            for k, g, t in [
                ("260-123440-0006.flac", 0.065, 0.0),
                ("1580-141083-0051.flac", 0.048, 0.6),
                ("4446-2273-0017.flac", 0.055, 1.2),
            ]
        ]
    else:
        dry = (
            [voice("4446-2273-0017.flac", 0.055)]
            if scene == "one-reflected"
            else [
                voice("6930-75918-0000.flac", 0.065),
                np.pad(voice("4446-2275-0005.flac", 0.050), (round(0.45 * RATE), 0)),
            ]
        )
        refs = []
        for x in dry:
            z = np.pad(x, (0, round(0.23 * RATE)))
            for t, g in ((0.04, 0.32), (0.11, -0.16), (0.23, 0.21)):
                i = round(t * RATE)
                z[i : i + len(x)] += g * x
            refs.append(z)
    refs = [np.pad(x, (0, max(map(len, refs)) - len(x))) for x in refs]
    mix = sum(refs)
    mix *= min(1.0, 0.85 / np.abs(mix).max())
    p = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    ).decompose((mix, RATE), tmp_path)

    def read(kind):
        return [
            load_audio(tmp_path / t.file).samples for t in p.tracks if t.kind == kind
        ]

    speech = read(TrackKind.SPEECH)
    assert p.metadata["speaker_count_estimated"] and len(speech) == len(refs)
    *_, order = permutation_metrics(mix, speech, refs, compute_audio_metrics=False)
    assert all(
        si_sdr(speech[i], ref) > floor
        for i, ref, floor in zip(order, refs, floors, strict=True)
    )
    assert (
        np.linalg.norm(
            mix
            - sum(speech + read(TrackKind.BACKGROUND) + read(TrackKind.MUSIC_VOCALS))
        )
        / np.linalg.norm(mix)
        < 0.01
    )
