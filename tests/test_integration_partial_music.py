"""带配乐的多人重叠中只找回主讲时，保留旧轨可听内容和未解决标记。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.asr import Transcriber
from bvr.decomposer import service
from bvr.decomposer.partial_music import ORIGIN
from bvr.evaluation import si_sdr, transcript_metrics, transcript_tracks


@pytest.mark.integration
def test_recover_main_speakers_over_music(tmp_path, monkeypatch):
    env = os.getenv("BVR_DIALOGUE_46")
    if not env:
        pytest.skip("set BVR_DIALOGUE_46 to a prepared BVR-Dialogue-46 corpus")
    root = Path(env)
    source = root / "cases" / "BVR-045"
    engine = Decomposer(DecompositionConfig(auto_download=False, num_threads=2))
    before, after = tmp_path / "original", tmp_path / "recovered"
    project = engine.decompose(source / "mix.wav", after)
    monkeypatch.setattr(service, "partial_music_dialogue", lambda *_: None)
    baseline = engine.decompose(source / "mix.wav", before)
    (old,) = [t for t in baseline.tracks if t.kind == TrackKind.SPEECH]
    speech = [t for t in project.tracks if t.kind == TrackKind.SPEECH]
    refs = [sf.read(f)[0] for f in sorted(source.glob("ref-*.wav"))]
    assert len(speech) == project.metadata["speakers_extracted"] == 2 < len(refs)
    assert project.metadata["separation_route"] == "music_first:partial_dialogue"
    assert project.metadata["music_first_unresolved_overlap"] is True
    assert "possible_unresolved_overlap" in project.warnings
    assert all(
        any(ORIGIN in note for note in t.notes)
        and {"sepformer-libri3mix", "convtasnet-libri3mix-16k", "spleeter"}
        <= set(t.models)
        for t in speech
    )
    (music,) = [t for t in project.tracks if t.kind == TrackKind.MUSIC]
    np.testing.assert_array_equal(
        sf.read(before / music.file)[0], sf.read(after / music.file)[0]
    )
    y = sf.read(before / old.file)[0]
    waves = [sf.read(after / t.file)[0] for t in speech]
    a = round(old.clips[0].start_ms * old.sample_rate / 1000)
    b = round(old.clips[-1].end_ms * old.sample_rate / 1000)
    for track, wave in zip(speech, waves, strict=True):
        assert track.clips[0].start_ms == old.clips[0].start_ms
        assert track.clips[-1].end_ms == old.clips[-1].end_ms
        assert not wave[:a].any() and not wave[b:].any()
    np.testing.assert_allclose(sum(waves), y, atol=1e-6, rtol=0)
    (background,) = [t for t in project.tracks if t.kind == TrackKind.BACKGROUND]
    total = sum(waves) + sf.read(after / background.file)[0]
    np.testing.assert_allclose(
        total, sf.read(after / "master.wav")[0], atol=1e-6, rtol=0
    )
    scores = np.array([[si_sdr(x, ref) for ref in refs] for x in waves])
    rows, cols = linear_sum_assignment(scores, maximize=True)
    assert scores[rows, cols].min() > 5
    assert set(cols) == {0, 1}

    if os.getenv("BVR_RUN_ASR_INTEGRATION") == "1":
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        case = next(c for c in manifest["cases"] if c["id"] == source.name)
        reference = {s["speaker"]: s["text"] for s in case["speakers"]}
        asr = Transcriber(auto_download=False, num_threads=2, use_itn=False)

        def errors(path):
            hyp = transcript_tracks(asr.transcribe_project(path, write=False))
            return transcript_metrics(reference, hyp).errors

        assert errors(after) < errors(before)
