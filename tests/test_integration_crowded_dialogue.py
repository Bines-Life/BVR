"""Match the exported WAVs to independent readers; no count or reference goes into BVR."""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.evaluation import si_sdr
from bvr.separation.wideband import WidebandSeparator


@pytest.mark.integration
@pytest.mark.parametrize(
    "scene,without_pair",
    [
        ("61-four", False),
        ("61-fifth", False),
        ("61-own-sibilants", False),
        ("61-high-fifth", False),
        ("61-four", True),
    ],
)
def test_unknown_count_crowded_dialogue(tmp_path, scene, without_pair):
    key = (
        "BVR_FIFTH_BAND_FIXTURES"
        if scene in {"61-own-sibilants", "61-high-fifth"}
        else "BVR_FIFTH_FIXTURES"
    )
    root = os.environ.get(key)
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip(f"requires {key} from fifth_speaker_trials.py and cached models")
    q = Path(root) / scene
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    )
    if without_pair:
        # A pre-upgrade offline cache has all existing assets and no two-person model.
        engine._pair_separator = WidebandSeparator(
            tmp_path / "empty", download=False, sources=2
        )
    x, rate = sf.read(q / "mix.wav", dtype="float32")
    project = tmp_path / "project"
    timeline = engine.decompose((x, rate), project)
    tracks = [t for t in timeline.tracks if t.kind is TrackKind.SPEECH]
    route = timeline.metadata["separation_route"]
    if without_pair:
        assert route == "conventional" and len(tracks) == 5
        return
    if scene in {"61-own-sibilants", "61-high-fifth"} and route == "conventional":
        # On ambiguous upper-band evidence abstaining must actually preserve
        # every previous stem, even the ones that the baseline misassigned.
        engine._pair_separator = WidebandSeparator(
            tmp_path / "empty", download=False, sources=2
        )
        fallback = tmp_path / "without-pair"
        engine.decompose((x, rate), fallback)

        def stems(d):
            return {f.name: f.read_bytes() for f in (d / "tracks").glob("*.wav")}

        assert stems(project) == stems(fallback)
        return
    refs = [sf.read(p, dtype="float32")[0] for p in sorted(q.glob("speech_*.wav"))]
    assert len(tracks) == len(refs) and route == "mono:verified_pair_auditions"
    waves = [sf.read(project / t.file, dtype="float32")[0] for t in tracks]
    scores = np.array([[si_sdr(e, r) for e in waves] for r in refs])
    rows, cols = linear_sum_assignment(-scores)
    # Every reader must be independently usable, including the extra speaker.
    assert min(scores[rows, cols]) > (6 if len(refs) == 5 else 9)
