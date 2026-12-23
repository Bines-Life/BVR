"""Test exported short words against sources that were never passed into BVR."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig


@pytest.mark.integration
def test_short_mandarin_turn_and_matched_singing_only_control(tmp_path, monkeypatch):
    sources = os.environ.get("BVR_MANDARIN_SOUNDTRACK_SOURCES")
    models = os.environ.get("BVR_MODELS_DIR")
    if not sources or not models:
        pytest.skip("requires local AISHELL-1/MIR-1K recordings and offline models")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from mandarin_soundtracks import RATE, fixtures

    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2), models_dir=models
    )
    cases = {
        "dev-a-short0",
        "fresh-f-short0",
        "dev-a-song-after-dialogue",
        "fresh-f-song-after-dialogue",
    }
    for name, refs, start, _ in fixtures(
        Path(sources), extra_pairs=True, song_controls=True
    ):
        if name not in cases:
            continue
        cases.remove(name)
        dest = tmp_path / name
        engine.decompose((refs.sum(0), RATE), dest)
        tl = json.loads((dest / "timeline.json").read_text())
        dirs = [t for t in tl["tracks"] if t["kind"] == "speech"]
        wave = lambda tr, folder=dest: sf.read(folder / tr["file"], dtype="float32")[0]
        speech = sum((wave(t) for t in dirs), start=np.zeros(refs.shape[1], np.float32))
        word = refs[0, start:]
        spoken = speech[start:]
        if name.endswith("dialogue"):
            assert (
                not np.any(spoken) and not tl["metadata"]["soundtrack_turn_intervals"]
            )
            continue
        assert len(dirs) == 1 and "soundtrack:short_interjection" in str(
            dirs[0]["notes"]
        )
        ix = np.flatnonzero(word)
        sl = slice(ix[0], ix[-1] + 1)
        target = word[sl]
        est = spoken[sl]
        gains = np.linalg.lstsq(refs[:, start:][:, sl].T, est, rcond=None)[0]
        assert gains[0] > 0.45 and abs(gains[1]) < 0.10
        assert est @ target > 0.80 * np.linalg.norm(est) * np.linalg.norm(target)
        assert np.linalg.norm(spoken[: sl.start]) + np.linalg.norm(
            spoken[sl.stop :]
        ) < 0.16 * np.linalg.norm(est)
        stems = [
            wave(t)
            for t in tl["tracks"]
            if t["kind"] in ("speech", "background", "music_vocals")
        ]
        err = refs.sum(0) - sum(stems)
        assert np.max(abs(err - err.mean())) < 2.0e-5
    assert not cases


@pytest.mark.integration
def test_verified_copy_with_a_contaminated_candidate_and_no_word_controls(monkeypatch):
    sources = os.environ.get("BVR_MANDARIN_SOUNDTRACK_SOURCES")
    if not sources:
        pytest.skip("requires local AISHELL-1/MIR-1K recordings")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from mandarin_soundtracks import fixtures

    from bvr.decomposer.soundtrack_copy import supported_copy

    checked = 0
    for name, refs, start, _ in fixtures(Path(sources), extra_pairs=True):
        if not name.endswith("both0"):
            continue
        speaker, singer, bed = refs[:, start:]
        prior = 0.6 * speaker
        song = 0.4 * speaker + singer
        lane = 0.4 * speaker + 0.16 * singer
        # Isolate this repair stage: a known target contains some of the rival.
        # The end-to-end test above gives BVR the mixture alone.
        move = supported_copy(lane, song, song + bed, prior, singer)
        gains = np.linalg.lstsq(refs[:, start:].T, move, rcond=None)[0]
        assert gains[0] > 0.15 and abs(gains[1]) < 0.015
        assert not supported_copy(0.35 * singer, song, song + bed, prior, singer).any()
        assert np.linalg.norm(
            supported_copy(lane, singer, singer + bed, prior, singer)
        ) < 0.01 * np.linalg.norm(singer)
        checked += 1
    assert checked == 6
