from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import (
    Decomposer,
    DecompositionConfig,
    EngineConfig,
    TrackKind,
    VoiceprintEngine,
)


@pytest.mark.integration
def test_real_decomposition_creates_aligned_multitrack_project(tmp_path) -> None:
    if os.environ.get("BVR_RUN_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_INTEGRATION=1 to run decomposition integration tests")
    models_dir = Path(os.environ["BVR_MODELS_DIR"])
    voxlock_dir = Path(os.environ["BVR_VOXLOCK_FIXTURES"])
    combined = voxlock_dir / "zh-combined.wav"
    female = voxlock_dir / "zh-voice-sample-f.wav"
    male = voxlock_dir / "zh-voice-sample-m.wav"
    if not all(path.is_file() for path in (combined, female, male)):
        pytest.skip("VoxLock reference audio fixtures are unavailable")

    output = tmp_path / "project"
    decomposer = Decomposer(
        DecompositionConfig(
            auto_download=False,
            num_threads=2,
            num_speakers=2,
            max_speakers=2,
        ),
        models_dir=models_dir,
    )
    project = decomposer.decompose(combined, output)
    speech = [track for track in project.tracks if track.kind is TrackKind.SPEECH]
    assert len(speech) == 2
    assert any(track.kind is TrackKind.BACKGROUND for track in project.tracks)

    master_info = sf.info(output / "master.wav")
    for track in project.tracks:
        info = sf.info(output / track.file)
        assert info.samplerate == master_info.samplerate
        assert info.frames == master_info.frames
        assert track.duration_ms == project.duration_ms

    verifier = VoiceprintEngine(
        EngineConfig(auto_download=False, num_threads=2),
        models_dir=models_dir,
        gallery_path=tmp_path / "voices.sqlite3",
    )
    labels = []
    for track in speech:
        female_score = verifier.pair_similarity(female, output / track.file)
        male_score = verifier.pair_similarity(male, output / track.file)
        labels.append("female" if female_score > male_score else "male")
        assert max(female_score, male_score) > 0.45
        assert max(female_score, male_score) - min(female_score, male_score) > 0.08
    assert set(labels) == {"female", "male"}

    timeline = json.loads((output / "timeline.json").read_text(encoding="utf-8"))
    assert timeline["schema_version"] == "bvr.timeline.v1"
    assert len(timeline["tracks"]) == len(project.tracks)


@pytest.mark.integration
def test_overlapping_speakers_are_separated_and_known_identity_is_mapped(
    tmp_path,
) -> None:
    if os.environ.get("BVR_RUN_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_INTEGRATION=1 to run decomposition integration tests")
    models_dir = Path(os.environ["BVR_MODELS_DIR"])
    audio_dir = Path(os.environ["BVR_TEST_AUDIO_DIR"])
    first = audio_dir / "speaker1_a_cn_16k.wav"
    same = audio_dir / "speaker1_b_cn_16k.wav"
    other = audio_dir / "speaker2_a_cn_16k.wav"
    if not all(path.is_file() for path in (first, same, other)):
        pytest.skip("reference speaker audio fixtures are unavailable")

    gallery_path = tmp_path / "voices.sqlite3"
    voiceprints = VoiceprintEngine(
        EngineConfig(auto_download=False, num_threads=2),
        models_dir=models_dir,
        gallery_path=gallery_path,
    )
    voiceprints.enroll("alice", [first, same])

    left, sample_rate = sf.read(first, dtype="float32")
    right, _ = sf.read(other, dtype="float32")
    length = max(len(left), len(right))
    mixture = np.clip(
        np.pad(left, (0, length - len(left))) + np.pad(right, (0, length - len(right))),
        -1.0,
        1.0,
    )
    mixture_path = tmp_path / "overlap.wav"
    sf.write(mixture_path, mixture, sample_rate)

    project = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2, max_speakers=2),
        models_dir=models_dir,
        gallery_path=gallery_path,
    ).decompose(mixture_path, tmp_path / "project")
    speech = [track for track in project.tracks if track.kind is TrackKind.SPEECH]
    assert len(speech) == 2
    assert sum(track.speaker_id == "alice" for track in speech) == 1
    assert any(track.identity_score and track.identity_score > 0.55 for track in speech)
