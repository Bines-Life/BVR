"""Use independently recorded Mandarin speech, singing and spoken lyrics as scoring references."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig


def inputs(monkeypatch, var):
    data = os.environ.get(var)
    models = os.environ.get("BVR_MODELS_DIR")
    if not data or not models:
        pytest.skip("requires local Mandarin recordings and offline models")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    return Path(data), Path(models)


@pytest.mark.integration
def test_singer_in_a_spoken_turn_moves_back_to_song_without_losing_the_reader(
    tmp_path, monkeypatch
):
    data, models = inputs(monkeypatch, "BVR_MANDARIN_SOUNDTRACK_SOURCES")
    from mandarin_soundtracks import RATE, fixtures, score

    from bvr.decomposer import soundtrack_repair

    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2), models_dir=models
    )
    key, refs, start, ix = next(
        x for x in fixtures(data, extra_pairs=True) if x[0] == "fresh-f-both0"
    )
    baseline, current = tmp_path / "before", tmp_path / "after"
    with monkeypatch.context() as m:
        m.setattr(
            soundtrack_repair,
            "remove_sung_components",
            lambda e, st, ts, song: (ts, song, []),
        )
        engine.decompose((refs.sum(0), RATE), baseline)
    tl = engine.decompose((refs.sum(0), RATE), current)
    assert tl.metadata["soundtrack_singing_from_speech"]
    old, new = (score(d, refs, start, ix) for d in (baseline, current))
    assert old["sung_to_speech"] - new["sung_to_speech"] > 0.07, key
    assert abs(old["spoken_to_speech"] - new["spoken_to_speech"]) < 0.025
    assert new["sung_to_song"] - old["sung_to_song"] > 0.07
    assert old["speech_tracks"] == new["speech_tracks"] == 1

    def diff(file):
        return (
            sf.read(current / file, dtype="float32")[0]
            - sf.read(baseline / file, dtype="float32")[0]
        )

    assert (
        np.max(
            abs(diff("tracks/speech.speaker_01.wav") + diff("tracks/music.vocals.wav"))
        )
        < 1e-6
    )
    for file in ("master.wav", "tracks/background.wav", "tracks/music.wav"):
        assert (current / file).read_bytes() == (baseline / file).read_bytes()


@pytest.mark.integration
def test_cinematic_heads_distinguish_same_singer_reading_and_singing(monkeypatch):
    data, models = inputs(monkeypatch, "BVR_MANDARIN_SUNG_ROLES")
    from mandarin_sung_roles import cases

    from bvr.models.manifest import CINEMATIC_MODEL

    path = models / CINEMATIC_MODEL.filename
    if not path.is_file():
        pytest.skip("requires optional cinematic weights")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CINEMATIC_MODEL.sha256
    from bvr.separation.cinematic import CinematicSeparator

    model = CinematicSeparator(path)
    for name, ref, start, mask in cases(data):
        if name not in ("ariel-song", "ariel-reading"):
            continue
        lo, hi = start - 32000, start + len(mask) + 32000
        indices = np.flatnonzero(mask) + start
        out = model.separate(ref[:, lo:hi].sum(0))
        gains = np.linalg.lstsq(ref[:, indices].T, out[:, indices - lo].T, rcond=None)[
            0
        ]
        if name.endswith("song"):
            assert gains[1, 1] > 0.70 and gains[1, 0] < 0.25
        else:
            assert gains[2, 0] > 0.70 and gains[2, 1] < 0.25


@pytest.mark.integration
def test_real_cinematic_transfer_preserves_all_the_other_audio():
    # Two complete exports from the same source and thread settings, differing
    # only in the opt-in. No raw media or private machine paths in the suite.
    root = os.environ.get("BVR_CINEMATIC_COMPARISON")
    if not root:
        pytest.skip("requires local paired film exports")
    old, new = [Path(root) / d / "BV1rC4y1Q7TQ" for d in ("发布分轨", "影视复核")]
    tl = json.loads((new / "timeline.json").read_text())
    assert [t["track_id"] for t in tl["tracks"] if t["kind"] == "speech"] == [
        "speech.speaker_01",
        "speech.speaker_02",
    ]
    assert {
        t["track_id"] for t in tl["tracks"] if "bandit-v2-multilingual" in t["models"]
    } == {"speech.speaker_02", "background", "music.vocals"}
    assert not (old / "tracks/music.vocals.wav").exists()
    assert (
        tl["metadata"]["soundtrack_singing_from_background"]
        == tl["metadata"]["soundtrack_singing_from_speech"]
    )
    assert tl["metadata"]["soundtrack_singing_from_speech"]

    def wave(d, name):
        return sf.read(d / "tracks" / name, dtype="float32")[0]

    song = wave(new, "music.vocals.wav")
    assert np.max(abs(song)) > 0.002
    moved = [
        wave(old, n) - wave(new, n) for n in ["speech.speaker_02.wav", "background.wav"]
    ]
    assert min(np.linalg.norm(z) for z in moved) > 0.1 * np.linalg.norm(song)
    assert np.max(abs(song - sum(moved))) < 1e-6
    for file in ("master.wav", "tracks/music.wav", "tracks/speech.speaker_01.wav"):
        assert (new / file).read_bytes() == (old / file).read_bytes()
