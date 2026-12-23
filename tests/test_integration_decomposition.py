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
from bvr.errors import ModelMismatchError
from bvr.evaluation.separation import si_sdr
from bvr.gallery import Gallery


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
    output.mkdir()
    previous_transcript = output / "timeline.asr.json"
    previous_transcript.write_text("{}", encoding="utf-8")
    decomposer = Decomposer(
        DecompositionConfig(
            auto_download=False,
            overwrite=True,
            num_threads=2,
            num_speakers=2,
            max_speakers=2,
        ),
        models_dir=models_dir,
    )
    project = decomposer.decompose(combined, output)
    assert not previous_transcript.exists()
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


@pytest.mark.integration
def test_gallery_guided_pair_matches_an_independent_enrollment_and_two_waveforms(
    tmp_path,
) -> None:
    if os.environ.get("BVR_RUN_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_INTEGRATION=1 to run decomposition integration tests")
    models = Path(os.environ["BVR_MODELS_DIR"])
    sources = Path(os.environ["BVR_TEST_AUDIO_DIR"])
    enrollment, target, other = (
        sources / f"{name}_cn_16k.wav"
        for name in ("speaker1_b", "speaker1_a", "speaker2_a")
    )
    if not all(p.is_file() for p in (enrollment, target, other)):
        pytest.skip("reference speaker audio fixtures are unavailable")
    db = tmp_path / "voices.sqlite3"
    VoiceprintEngine(
        EngineConfig(auto_download=False), models_dir=models, gallery_path=db
    ).enroll("alice", enrollment)
    waves = [sf.read(path, dtype="float32")[0] for path in (target, other)]
    length = max(map(len, waves))
    refs = [np.pad(wave, (0, length - len(wave))) for wave in waves]
    output = tmp_path / "guided"
    project = Decomposer(
        DecompositionConfig(auto_download=False, gallery_guided=True),
        models_dir=models,
        gallery_path=db,
    ).decompose((np.clip(refs[0] + refs[1], -1, 1), 16000), output)
    speech = [c for c in project.tracks if c.kind is TrackKind.SPEECH]
    assert len(speech) == 2 and {c.speaker_id for c in speech} == {"alice", None}
    for track in speech:
        audio, _ = sf.read(output / track.file, dtype="float32")
        index = 0 if track.speaker_id == "alice" else 1
        score = si_sdr(audio, refs[index])
        assert score >= 0 and score >= si_sdr(audio, refs[1 - index]) + 3


@pytest.mark.integration
def test_real_dialogue_over_music_keeps_two_active_speech_tracks(tmp_path) -> None:
    if os.environ.get("BVR_RUN_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_INTEGRATION=1 to run decomposition integration tests")
    audio_value = os.environ.get("BVR_REAL_CASE_AUDIO", "")
    if not audio_value:
        pytest.skip(
            "set BVR_REAL_CASE_AUDIO to run the real overlaid-dialogue regression"
        )
    audio_path = Path(audio_value)
    if not audio_path.is_file():
        pytest.skip(f"real-case audio is unavailable: {audio_path}")
    models_dir = Path(os.environ["BVR_MODELS_DIR"])

    output = tmp_path / "project"
    project = Decomposer(
        DecompositionConfig(
            auto_download=False,
            num_threads=2,
            max_speakers=8,
        ),
        models_dir=models_dir,
    ).decompose(audio_path, output)
    speech = [track for track in project.tracks if track.kind is TrackKind.SPEECH]

    assert len(speech) == 2
    assert project.metadata["separation_route"] == "music_first:overlap_separation"
    assert project.metadata["max_speakers"] == 8
    assert project.metadata["speakers_extracted"] == 2
    assert project.metadata["music_first_overlap_residual_ratio"] <= 0.30
    assert "crosstalk_gate_fallbacks" not in " ".join(project.warnings)
    for track in speech:
        clip_duration = sum(
            (clip.end_ms - clip.start_ms) / 1000.0 for clip in track.clips
        )
        assert 0.6 <= clip_duration < 0.98 * (project.duration_ms / 1000.0)
        samples, sample_rate = sf.read(output / track.file, dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        mask = np.zeros(len(samples), dtype=bool)
        for clip in track.clips:
            first = round(clip.start_ms * sample_rate / 1000.0)
            last = round(clip.end_ms * sample_rate / 1000.0)
            mask[first:last] = True
        active_rms = float(np.sqrt(np.mean(np.square(samples[mask]))))
        assert active_rms > 0.01


@pytest.mark.integration
@pytest.mark.parametrize(
    "model", ["wespeaker_en_r34_lm", "eres2net_wespeaker", "titanet_large"]
)
def test_gallery_naming_model_is_independent_of_separation(tmp_path, model) -> None:
    if os.environ.get("BVR_RUN_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_INTEGRATION=1 to run model integration tests")
    models = Path(os.environ["BVR_MODELS_DIR"])
    if (
        model == "titanet_large"
        and not (models / "nemo_en_titanet_large.onnx").is_file()
    ):
        pytest.skip("optional TitaNet-Large weights are unavailable")
    sources = Path(os.environ["BVR_TEST_AUDIO_DIR"])
    first = sources / "speaker1_a_cn_16k.wav"
    query = sources / "speaker1_b_cn_16k.wav"
    if not (first.is_file() and query.is_file()):
        pytest.skip("reference speaker audio fixtures are unavailable")
    db = tmp_path / "en.sqlite3"
    engine = VoiceprintEngine(
        EngineConfig(auto_download=False, embedding_model=model),
        gallery_path=db,
        models_dir=models,
    )
    engine.enroll("alice", first)
    assert engine.identify(query).speaker_id == "alice"
    cfg = DecompositionConfig(
        auto_download=False,
        num_speakers=1,
        max_speakers=1,
        enable_blind_speaker_separation=False,
        enable_target_extraction=False,
        enable_music_separation=False,
        enable_event_tracks=False,
    )
    anonymous_dir, named_dir = tmp_path / "anonymous", tmp_path / "named"
    anonymous = Decomposer(cfg, models_dir=models).decompose(query, anonymous_dir)
    decomposer = Decomposer(cfg, models_dir=models, gallery_path=db)
    named = decomposer.decompose(query, named_dir)
    assert named.metadata["gallery_model"] == model
    assert named.metadata["voiceprint_model"] == "eres2net_base"
    assert any(track.speaker_id == "alice" for track in named.tracks)
    for old, new in zip(anonymous.tracks, named.tracks, strict=True):
        assert old.kind == new.kind
        assert (anonymous_dir / old.file).read_bytes() == (
            named_dir / new.file
        ).read_bytes()
        if new.speaker_id:
            assert model in new.models
    # Reopening a compatible gallery reuses its model. A new default gallery
    # must bind to the original embedder and its compatible vector dimension.
    alternative = decomposer._identity_embedder
    decomposer._open_identity_gallery(db)
    assert decomposer._identity_embedder is alternative
    incompatible = tmp_path / "incompatible.sqlite3"
    Gallery(
        incompatible,
        model_id=engine.embedding_recipe_id,
        model_sha256="changed",
        embedding_dim=alternative.dim,
    )
    with pytest.raises(ModelMismatchError):
        decomposer._open_identity_gallery(incompatible)
    assert decomposer._identity_embedder is alternative
    assert decomposer._gallery.path == db
    default_db = tmp_path / "default.sqlite3"
    default_db.touch()
    decomposer._open_identity_gallery(default_db)
    assert decomposer._identity_embedder is decomposer._embedder
    assert decomposer._identity_config is decomposer._engine_config
