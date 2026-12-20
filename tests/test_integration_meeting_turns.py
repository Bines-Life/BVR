"""Export unknown-count meetings from the mix before reading the scoring microphones."""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig, TrackKind


@pytest.mark.integration
@pytest.mark.parametrize(
    "name,preserve",
    [("EN2002b-three", None), ("ES2004b-three", "speech.speaker_02.wav")],
)
def test_three_actual_meeting_speakers(tmp_path, name, preserve, monkeypatch):
    if os.environ.get("BVR_RUN_AMI") != "1":
        pytest.skip("requires AMI mixture and four individual microphone shards")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from ami_meeting_trials import GROUPS, excerpts
    from ami_microphone_refs import read_microphones
    from score_ami_microphones import microphone_scores

    group = "additional" if preserve else "original"
    entries = excerpts(Path(os.environ["BVR_AMI_MIX_SHARD"]), group=group)
    _, x, _, who = next(r for r in entries if r[0] == name)
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=3),
        models_dir=os.environ["BVR_MODELS_DIR"],
    )
    dest = tmp_path / name
    project = engine.decompose((x, 16000), dest)
    tracks = [t for t in project.tracks if t.kind is TrackKind.SPEECH]
    assert len(tracks) == 3
    assert project.metadata["separation_route"] == "mono:verified_overlap_turns"
    read = lambda f: sf.read(f, dtype="float32")[0]
    waves = [read(dest / t.file) for t in tracks]
    assert all(t.clips for t in tracks)
    np.testing.assert_allclose(
        np.sum(waves, axis=0) + read(dest / "tracks/background.wav"),
        read(dest / "master.wav"),
        rtol=0,
        atol=1.5e-6,
    )
    if preserve:
        # Pass the identical media through the ordinary two-speaker export; the
        # repair may never change the waveform of the already isolated guide.
        from bvr.decomposer import service

        monkeypatch.setattr(service, "split_mixed_turn", lambda *_: None)
        original = tmp_path / "original"
        base = engine.decompose((x, 16000), original)
        assert base.metadata["speakers_extracted"] == 2
        assert (dest / "tracks" / preserve).read_bytes() == (
            original / "tracks" / preserve
        ).read_bytes()
    meeting = name.split("-")[0]
    start = GROUPS[group][meeting][3]
    mics = read_microphones(
        sorted(
            Path(os.environ["BVR_AMI_HEADSETS"]).glob(
                os.environ.get("BVR_AMI_HEADSET_GLOB", "asr-?.parquet")
            )
        ),
        {name: (meeting, start, len(x))},
    )[name]
    scores = microphone_scores(x, waves, who, mics)
    assert scores["usable"]
    for s in scores["people"].values():
        assert s is not None and s["si_sdr"] > 4.5 and s["overlap_si_sdr"] > 4
