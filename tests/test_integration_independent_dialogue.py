"""Unknown-count separation scored against the original utterances after writing WAVs."""

import os
from pathlib import Path

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.audio import load_audio
from bvr.evaluation.separation import permutation_metrics, si_sdr

RATE = 16000


@pytest.fixture
def run(tmp_path):
    root = os.environ.get("BVR_STEREO_TEST_SOURCES")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip("requires public fixtures and the optional separator")

    def clip(name, level, start=0):
        x = load_audio(Path(root) / name).samples[start * RATE : (start + 10) * RATE]
        return x * (level / np.sqrt(np.mean(x * x)))

    def extract(mix, refs):
        gain = min(1.0, 0.85 / np.max(np.abs(mix)))
        mix = mix * gain
        mid = mix if mix.ndim == 1 else mix.mean(axis=1)
        proj = Decomposer(
            DecompositionConfig(auto_download=False, num_threads=4),
            models_dir=os.environ.get("BVR_MODELS_DIR"),
        ).decompose((mix, RATE), tmp_path)

        def read(kind):
            return [
                load_audio(tmp_path / t.file).samples
                for t in proj.tracks
                if t.kind == kind
            ]

        speech = read(TrackKind.SPEECH)
        assert proj.metadata["speaker_count_estimated"] and len(speech) == len(refs)
        *_, order = permutation_metrics(mid, speech, refs, compute_audio_metrics=False)
        reconstructed = sum(
            speech + read(TrackKind.BACKGROUND) + read(TrackKind.MUSIC_VOCALS)
        )
        assert np.linalg.norm(mid - reconstructed) / np.linalg.norm(mid) < 0.01
        return [speech[i] for i in order]

    return clip, extract


@pytest.mark.integration
def test_recovers_two_missing_mono_voices_without_losing_the_third(run):
    clip, extract = run
    n = 8 * RATE
    refs = [
        clip(name, level)[:n]
        for name, level in [
            ("6930-75918-0000.flac", 0.055),
            ("4446-2275-0005.flac", 0.047),
            ("8555-284447-0001.flac", 0.042),
        ]
    ]
    refs = [np.pad(x, (0, n - len(x))) for x in refs]
    tracks = extract(sum(refs), refs)
    for t, ref, floor in zip(tracks, refs, (8, 8, 15), strict=True):
        assert si_sdr(t, ref) > floor


@pytest.mark.integration
def test_two_dialogue_stems_keep_their_speaker_across_a_long_song(run):
    clip, extract = run
    n = 5 * RATE
    refs = [
        np.tile(clip(name, level)[:n], 3)
        for name, level in [
            ("198-209-0000.ogg", 0.065),
            ("3436-172162-0000.ogg", 0.050),
        ]
    ]
    s = sum(refs)
    song = np.tile(clip("Karissa_Hobbs_-_Lets_Go_Fishin.ogg", 0.060, 42)[:n], 3)
    tracks = extract(
        np.column_stack((1.65 * s + 0.75 * song, 0.35 * s + 1.25 * song)), refs
    )
    # Keep one mapping for the whole program, including either side of a join.
    for t, ref in zip(tracks, refs, strict=True):
        assert (
            min(si_sdr(t[k : k + n], ref[k : k + n]) for k in range(0, len(t), n)) > 10
        )
