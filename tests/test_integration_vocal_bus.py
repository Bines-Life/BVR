"""Unknown-count exports for a clean Libri3Mix scene that also triggers music-first."""

import csv
import os
from itertools import islice
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.evaluation.separation import permutation_metrics, si_sdr


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["mono", "across-windows", "stereo", "mix-witness"])
def test_music_tag_cannot_hide_three_overlapping_talkers(tmp_path, mode):
    witness = mode == "mix-witness"
    root = os.environ.get(
        "BVR_LIBRIMIX_NEXT_TEST_SOURCES" if witness else "BVR_LIBRIMIX_TEST_SOURCES"
    )
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip(
            "requires the public fixtures from benchmarks/librimix_prefix.py and local models"
        )
    path = Path(root)
    with (path / "libri3mix_test-clean.csv").open(newline="") as f:
        row = next(islice(csv.DictReader(f), 8 if witness else 4, None))
    refs = []
    for i in (1, 2, 3):
        x, sr = sf.read(path / Path(row[f"source_{i}_path"]).name, dtype="float32")
        assert sr == 16000
        refs.append(x * float(row[f"source_{i}_gain"]))
    n = min(map(len, refs))
    refs = [z[:n] for z in refs]
    if mode == "across-windows":
        refs = [np.tile(z, 3) for z in refs]
    a, b, c = refs
    mix = (
        np.column_stack([1.35 * a + 0.4 * b + c, 0.65 * a + 1.6 * b + c])
        if mode == "stereo"
        else sum(refs)
    )
    gain = min(1, 0.85 / np.abs(mix).max())
    mix = mix * gain
    refs = [s * gain for s in refs]
    mid = mix.mean(axis=1) if mix.ndim == 2 else mix
    proj = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    ).decompose((mix, 16000), tmp_path)
    assert (
        proj.metadata["speaker_count_estimated"]
        and proj.metadata["separation_route"] == "music_first:verified_vocal_dialogue"
    )

    def audio(kind):
        return [
            sf.read(tmp_path / t.file, dtype="float32")[0]
            for t in proj.tracks
            if t.kind is kind
        ]

    speech = audio(TrackKind.SPEECH)
    assert len(speech) == 3
    *_, order = permutation_metrics(mid, speech, refs, compute_audio_metrics=False)
    for k, ref in zip(order, refs, strict=True):
        assert (
            min(
                si_sdr(speech[k][start : start + n], ref[start : start + n])
                for start in range(0, len(ref), n)
            )
            > 9
        )
    if witness:
        # One global assignment; assess the quiet recovered talker against
        # their own speech while both previously exported talkers are active.
        width = 320
        power = np.pad(refs, ((0, 0), (0, -n % width))).reshape(3, -1, width)
        level = np.mean(power**2, axis=2)
        active = level > np.maximum(
            10 ** (-55 / 10), level.max(axis=1, keepdims=True) * 10 ** (-35 / 10)
        )
        together = active.all(axis=0).repeat(width)[:n]
        assert together.sum() >= 2.5 * 16000
        assert all(
            si_sdr(speech[k][together], ref[together]) > 9
            for k, ref in zip(order, refs, strict=True)
        )
    total = sum([*speech, *audio(TrackKind.MUSIC_VOCALS), *audio(TrackKind.BACKGROUND)])
    assert np.linalg.norm(mid - total) < 0.005 * np.linalg.norm(mid)
