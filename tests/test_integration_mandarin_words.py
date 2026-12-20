"""Unknown-count exports scored against separately recorded Mandarin speech and singing."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig
from bvr.audio import normalize_level


def _inputs(monkeypatch, var):
    data, models = os.environ.get(var), os.environ.get("BVR_MODELS_DIR")
    if not data or not models:
        pytest.skip("requires local Mandarin recordings and offline models")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    return Path(data), Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2), models_dir=models
    )


@pytest.mark.integration
def test_whole_word_returns_to_its_reader_without_inventing_control_speech(
    tmp_path, monkeypatch
):
    sources, engine = _inputs(monkeypatch, "BVR_MANDARIN_WORD_SOURCES")
    from mandarin_interjections import word_cases
    from mandarin_soundtracks import RATE, score
    from mandarin_word_returns import per_speaker

    for name, refs, start, ix in word_cases(sources):
        dest = tmp_path / name
        engine.decompose((refs.sum(0), RATE), dest)
        tl = json.loads((dest / "timeline.json").read_text())
        buses = score(dest, refs, start, ix)
        speakers = per_speaker(dest, refs, start, ix)
        if name.endswith("-control"):
            assert not tl["metadata"]["soundtrack_returned_words"]
            assert not any(r["singer_gain"] or r["word_gain"] for r in speakers)
            continue
        turns = tl["metadata"]["soundtrack_returned_words"]
        assert len(turns) == 1 and sum(
            round(turns[0][0] * RATE) <= n < round(turns[0][1] * RATE)
            for n in start + ix
        ) >= 0.8 * len(ix)
        owner = max(speakers, key=lambda r: r["cue_gain"])
        assert owner["cue_gain"] > 0.70 and owner["word_gain"] > 0.33
        assert abs(owner["singer_gain"]) < 0.07 and buses["spoken_to_song"] < 0.22
        assert not any(abs(t["word_gain"]) > 0.01 for t in speakers if t is not owner)
        audio = [
            sf.read(dest / t["file"], dtype="float32")[0]
            for t in tl["tracks"]
            if t["kind"] in ("speech", "music_vocals", "background")
        ]
        err = refs.sum(0) - sum(audio)
        assert np.max(abs(err - err.mean())) < 2e-5


@pytest.mark.integration
def test_song_alone_cannot_confirm_a_copy_even_if_prior_contains_the_singer(
    monkeypatch,
):
    sources, e = _inputs(monkeypatch, "BVR_MANDARIN_SOUNDTRACK_SOURCES")
    from mandarin_soundtracks import RATE, fixtures

    from bvr.decomposer.soundtrack_returned_copy import _estimate

    # Isolate the decision *after* blind separation by giving it plausible,
    # deliberately contaminated lanes. Two different phrases enroll the reader.
    checked = valid = 0
    for name, refs, start, _ in fixtures(sources, extra_pairs=True):
        if not name.endswith("both0"):
            continue
        cue = refs[0, :start]
        nz = np.flatnonzero(cue)
        cue = cue[nz[0] : nz[-1] + 1]
        own = [
            SimpleNamespace(vector=e._embedder.embed(normalize_level(z), RATE))
            for z in np.array_split(cue, 2)
        ]
        d, s, b = refs[:, start : start + 2 * RATE]
        for actual_copy in (False, True):
            if actual_copy:
                prior, song, guide, rival = (
                    0.65 * d + 0.15 * s,
                    0.35 * d + 0.85 * s,
                    0.31 * d + 0.12 * s,
                    0.55 * s + 0.12 * d,
                )
            else:
                prior, song, guide, rival = (
                    0.4 * d + 0.65 * s,
                    0.35 * s,
                    0.3 * d + 0.27 * s,
                    0.55 * s + 0.4 * b,
                )
            model = SimpleNamespace(separate=lambda _z, g=guide, n=rival: [g, n])
            engine = SimpleNamespace(
                sample_rate=RATE,
                config=e.config,
                _embedder=e._embedder,
                _pair_separator=model,
                _wideband=SimpleNamespace(
                    separate=lambda _z, g=guide, n=rival, bed=b: [
                        0.95 * g,
                        n,
                        0.2 * bed,
                    ]
                ),
            )
            move = _estimate(engine, prior, song, song + b, slice(None), own, [])
            if not actual_copy:
                assert move is None, name
            elif move is not None:
                gains = np.linalg.lstsq(
                    refs[:, start : start + 2 * RATE].T, move, rcond=None
                )[0]
                assert gains[0] > 0.1 and gains[0] > abs(gains[1]), name
                valid += 1
        checked += 1
    assert checked == 6 and valid >= 2


@pytest.mark.integration
def test_a_different_preceding_reader_does_not_acquire_the_word(tmp_path, monkeypatch):
    others = os.environ.get("BVR_MANDARIN_SOUNDTRACK_SOURCES")
    if not others:
        pytest.skip("requires independent preceding readers")
    sources, engine = _inputs(monkeypatch, "BVR_MANDARIN_WORD_SOURCES")
    from mandarin_interjections import word_cases
    from mandarin_soundtracks import RATE
    from mandarin_word_returns import per_speaker, with_different_reader

    selected = {
        "research-stranger-dev-a",
        "research-stranger-hold-c",
        "research-stranger-hold-d",
        "innovate-stranger-dev-b",
    }
    for name, refs, start, ix in with_different_reader(
        word_cases(sources), Path(others) / "aishell"
    ):
        if name not in selected:
            continue
        selected.remove(name)
        dest = tmp_path / name
        engine.decompose((refs.sum(0), RATE), dest)
        speakers = per_speaker(dest, refs, start, ix)
        reader = max(speakers, key=lambda s: s["cue_gain"])
        # Only reject giving the stranger to the old reader. A future version
        # may quite correctly export a separate track for the newcomer.
        assert reader["cue_gain"] > 0.7 and abs(reader["word_gain"]) < 0.03
    assert not selected


@pytest.mark.integration
def test_brief_word_over_song_cannot_inherit_an_unrelated_reader(tmp_path, monkeypatch):
    # A separator can isolate the word cleanly yet still assign it to the reader
    # from the introduction. Exercise both routes on the same word and singer.
    held = os.environ.get("BVR_MANDARIN_BRIEF_READERS")
    words = os.environ.get("BVR_MANDARIN_HELD_WORDS")
    if not held or not words:
        pytest.skip("requires reserved Mandarin words and separate preceding readers")
    _, engine = _inputs(monkeypatch, "BVR_MANDARIN_HELD_WORDS")
    from mandarin_word_returns import held_out, per_speaker, with_held_out_reader

    selected = [row for row in held_out(Path(words)) if row[0] == "accelerate"]
    seen = 0
    for name, refs, start, ix in with_held_out_reader(selected, Path(held)):
        dest = tmp_path / name
        engine.decompose((refs.sum(0), 16000), dest)
        row = max(per_speaker(dest, refs, start, ix), key=lambda s: s["cue_gain"])
        assert row["cue_gain"] > 0.7 and abs(row["word_gain"]) < 0.03
        seen += 1
    assert seen == 2
