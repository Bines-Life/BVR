"""Optional three-voice regression against the original two-stem project."""

import json
import os
from itertools import pairwise, permutations
from pathlib import Path

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, EngineConfig, TrackKind
from bvr.audio import load_audio, normalize_level
from bvr.embedding import CamPlusEmbedder
from bvr.speaker_clustering import cluster_speaker_embeddings


@pytest.mark.integration
def test_two_voices_in_the_old_second_track_get_separate_outputs(tmp_path):
    source = os.environ.get("BVR_MERGED_DIALOGUE_AUDIO")
    baseline = os.environ.get("BVR_MERGED_DIALOGUE_BASELINE")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not source or not baseline:
        pytest.skip("requires BV1bB4y1j7PJ and its two-speaker main baseline")
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    )
    output = tmp_path / "project"
    project = engine.decompose(source, output)
    speech = [t for t in project.tracks if t.kind is TrackKind.SPEECH]
    assert project.metadata["speaker_count_estimated"]
    assert len(speech) == 3

    original = Path(baseline)
    old = [
        t
        for t in json.loads((original / "timeline.json").read_text(encoding="utf-8"))[
            "tracks"
        ]
        if t["kind"] == "speech"
    ]
    assert len(old) == 2
    first, mixed = [load_audio(original / t["file"]).samples for t in old]
    preserved, *children = [load_audio(output / t.file).samples for t in speech]
    assert np.linalg.norm(preserved - first) / np.linalg.norm(first) < 0.01
    assert (
        np.linalg.norm(children[0] + children[1] - mixed) / np.linalg.norm(mixed) < 0.01
    )

    # The listener identified two voices on the old second track but supplied
    # no timed labels. Use a different model and window size on the baseline
    # only; compare its partition to which actual output carries the signal.
    model_path, model_id, _ = engine.models.speaker_model("campplus")
    validator = CamPlusEmbedder(
        model_path,
        EngineConfig(num_threads=2, embedding_model="campplus"),
        model_id=model_id,
    )
    vectors, weights, energy = [], [], []
    rate = engine.sample_rate
    for clip in old[1]["clips"]:
        start = round(clip["start_ms"] * rate / 1000)
        end = round(clip["end_ms"] * rate / 1000)
        count = max(1, round((end - start) / (rate * 1.6)))
        for lo, hi in pairwise(np.linspace(start, end, count + 1).round().astype(int)):
            if hi - lo < 0.72 * rate:
                continue
            vectors.append(validator.embed(normalize_level(mixed[lo:hi]), rate))
            weights.append(hi - lo)
            energy.append(
                [np.sum(np.square(c[lo:hi], dtype=np.float64)) for c in children]
            )
    labels = np.asarray(
        cluster_speaker_embeddings(vectors, weights=weights, num_speakers=2).labels
    )
    energy = np.asarray(energy)
    # Require both voices to be retained, independent of exported track order.
    best = max(
        min(
            energy[labels == g, mapping[g]].sum() / energy[labels == g].sum()
            for g in (0, 1)
        )
        for mapping in permutations((0, 1))
    )
    assert best > 0.95
