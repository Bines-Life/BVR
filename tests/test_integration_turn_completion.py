"""Measure the actual speaker/background move on an unknown-count video project."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def _waves(folder):
    return {
        p.relative_to(folder): hashlib.sha256(p.read_bytes()).digest()
        for p in folder.rglob("*.wav")
    }


@pytest.mark.integration
def test_owned_ending_in_actual_mandarin_video_exports():
    folders = [
        os.environ.get(v)
        for v in ("BVR_TURN_COMPLETION_BASE", "BVR_TURN_COMPLETION_EXPORT")
    ]
    if not all(folders):
        pytest.skip(
            "requires baseline and candidate video projects rendered with the same settings"
        )
    old, new = [Path(d) / "BV14bC1zAEES" for d in folders]
    tl = json.loads((new / "timeline.json").read_text())
    before = json.loads((old / "timeline.json").read_text())
    assert not before["metadata"]["recover_dialogue_gaps"]
    assert tl["metadata"]["recover_dialogue_gaps"]
    rate = tl["sample_rate"]
    assert (
        tl["metadata"]["speakers_extracted"]
        == before["metadata"]["speakers_extracted"]
        == 7
    )
    [(start, end)] = tl["metadata"]["soundtrack_completed_dialogue"]
    assert 56.58 <= start < 56.62 and 56.67 <= end <= 56.71
    a, b = _waves(old), _waves(new)
    assert a.keys() == b.keys()
    speaker, bg = (
        Path("tracks") / name for name in ("speech.speaker_07.wav", "background.wav")
    )
    assert {name for name in a if a[name] != b[name]} == {speaker, bg}

    def read(d, k):
        return sf.read(d / k, dtype="float64")[0]

    moved = read(new, speaker) - read(old, speaker)
    left = read(old, bg) - read(new, bg)
    np.testing.assert_allclose(left, moved, atol=1e-6, rtol=0)
    l, h = round(start * rate), round(end * rate)
    assert np.linalg.norm(moved[l:h]) > 0.003 * np.sqrt(h - l)
    assert (
        np.max(abs(moved[: l - rate // 100])) < 1e-6
        and np.max(abs(moved[h + rate // 100 :])) < 1e-6
    )
    for tr in tl["tracks"]:
        if tr["file"] in (bg.as_posix(), speaker.as_posix()):
            assert {
                "spleeter",
                "voxlock",
                "convtasnet-libri2mix-16k",
                "convtasnet-libri3mix-16k",
            } <= set(tr["models"])
    # The existence of a song and short answers in another video is not a
    # reason to extend them; preserve every exported sample on the same run.
    gu = "BV1MHUsY1EQu"
    assert _waves(Path(folders[0]) / gu) == _waves(Path(folders[1]) / gu) != {}


@pytest.mark.integration
def test_independent_mandarin_voices_never_complete_one_another(monkeypatch):
    from bvr import Decomposer, DecompositionConfig

    models, sources = (
        os.environ.get(k) for k in ("BVR_MODELS_DIR", "BVR_MANDARIN_SOUNDTRACK_SOURCES")
    )
    if not models or not sources:
        pytest.skip("requires local Mandarin readers, singers and offline separators")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from mandarin_turn_completions import probe

    e = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2), models_dir=models
    )
    keys = {
        "dev-b-known",
        "hold-c-overlap",
        "hold-d-stranger",
        "fresh-e-singing",
        "fresh-f-silence",
    }
    result = probe(e, Path(sources), selected=keys)
    assert result.keys() == keys
    for row in result.values():
        assert abs(row["tail_gains"][1]) < 0.05 and abs(row["tail_gains"][2]) < 0.05


@pytest.mark.integration
def test_completed_syllable_does_not_take_the_independent_interrupter():
    path = os.environ.get("BVR_TURN_COMPLETION_CHALLENGES")
    if not path:
        pytest.skip(
            "requires turn_completion_challenges.py report for the original video"
        )
    rows = json.loads(Path(path).read_text())
    modes = (
        "replace",
        "overlap",
        "early-overlap",
        "middle-overlap",
        "late-overlap",
        "early-quiet-overlap",
        "late-quiet-overlap",
    )
    names = (
        "BAC009S0915W0407",
        "BAC009S0769W0329",
        "ariel-sung",
        "ariel-spoken",
        "heycat-sung",
        "heycat-spoken",
    )
    for name in names:
        for mode in modes:
            assert abs(rows[name + ":" + mode]["intruder"]) < 0.05
    # With a quieter singer under the onset, retain measurable dialogue. A
    # blanket rejection of every trial is not a successful separation.
    onset = rows["ariel-sung:early-quiet-overlap"]
    assert onset["edits"] and onset["target"] > 0.25
