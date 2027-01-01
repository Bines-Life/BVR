"""Guardrails for late dual-model review, independent of model downloads."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig
from bvr.decomposer.four_dialogue import ORIGIN as FOUR_ORIGIN
from bvr.decomposer.identity_review import model_vectors, passes_pair, review_tracks
from bvr.decomposer.types import _RenderedTrack, _SpeechCandidate
from bvr.timeline import RenderMode, TimelineClip, TrackKind

RATE = 16000


def track(name, turns):
    wave = np.zeros(RATE * 30, np.float32)
    clips = []
    for second, identity in turns:
        t = np.arange(RATE) / RATE
        wave[second * RATE : (second + 1) * RATE] = 0.06 * np.sin(
            2 * np.pi * (200 + identity * 100) * t
        )
        clips.append(TimelineClip(second * 1000, (second + 1) * 1000))
    return _RenderedTrack(
        name, TrackKind.SPEECH, name, wave, RenderMode.SEPARATED_STEM, tuple(clips)
    )


def embedding(w, rate):
    tone = np.argmax(np.abs(np.fft.rfft(w)))
    return np.eye(4)[(tone - 200) // 100].astype(np.float32)


def second(w, rate):
    return np.pad(embedding(w, rate), (0, 3))


def review(ts, limit=8):
    return review_tracks(ts, RATE, [embedding, second], limit)


@pytest.mark.parametrize(
    ("origins", "count"),
    [
        ((FOUR_ORIGIN,), 4),
        (("sepformer:sepformer_3mix",), 5),
        ((FOUR_ORIGIN, "sepformer:sepformer_3mix"), 5),
    ],
)
def test_render_mode_does_not_reopen_four_speaker_identity_decisions(
    origins, count, tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks.identity_replay import replay

    def five_tones(w, rate):
        peak = np.argmax(np.abs(np.fft.rfft(w)))
        return np.eye(5)[(peak - 200) // 100]

    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(auto_download=False)
    engine._gallery = engine._gallery_warning = None
    nets = [five_tones, lambda w, sr: five_tones(w, sr)[::-1]]
    engine._identity_models = lambda: (
        [SimpleNamespace(embed=f) for f in nets],
        {},
    )
    # Six one-second turns fit into eight seconds and can trigger a late split.
    clips = tuple((1.4 * i, 1.4 * i + 1, 0.9) for i in range(6))
    candidates = []
    for i in range(4):
        audio = np.zeros(8 * RATE, np.float32)
        for j, (start, end, _) in enumerate(clips):
            tone = 200 + (j % 2) * 100 if i == 0 else 300 + 100 * i
            audio[round(start * RATE) : round(end * RATE)] = 0.05 * np.sin(
                2 * np.pi * tone * np.arange(RATE) / RATE
            )
        candidates.append(
            _SpeechCandidate(
                audio, clips, np.eye(5)[i], 0.9, origins if i == 0 else (FOUR_ORIGIN,)
            )
        )
    stems = engine._speech_rendered_tracks(candidates, 1.0, 8.0)
    reviewed, audit = engine._review_speaker_tracks(stems)
    assert all(t.render_mode is RenderMode.SEPARATED_STEM for t in reviewed)
    assert len(reviewed) == count
    assert len(audit["changes"]) == count - 4

    rows = []
    for stem in stems:
        name = f"{stem.track_id}.wav"
        sf.write(tmp_path / name, stem.audio, RATE, subtype="PCM_24")
        rows.append(
            {
                "file": name,
                "kind": "speech",
                "track_id": stem.track_id,
                "label": stem.label,
                "render_mode": stem.render_mode.value,
                "notes": stem.notes,
                "clips": [
                    {"start_ms": c.start_ms, "end_ms": c.end_ms} for c in stem.clips
                ],
            }
        )

    def replay_count():
        manifest = {"tracks": rows, "metadata": {"max_speakers": 8}}
        (tmp_path / "timeline.json").write_text(json.dumps(manifest), encoding="utf-8")
        return replay(tmp_path, nets)["after"]

    assert replay_count() == count
    if origins == (FOUR_ORIGIN,):
        # Legacy stems and lookalike tags keep their original eligibility.
        del rows[0]["notes"]
        assert replay_count() == 5
        rows[0]["notes"] = [f"origin={FOUR_ORIGIN}_extra", f"other={FOUR_ORIGIN}"]
        assert replay_count() == 5


def test_complementary_speaker_merges_once_without_affecting_other_buses():
    a = track("a", [(1, 0), (3, 0), (5, 0)])
    b = track("b", [(10, 0), (14, 0), (18, 0)])
    c = track("c", [(1, 1), (3, 1), (5, 1)])
    bg = replace(c, kind=TrackKind.BACKGROUND, track_id="background")
    xs, events = review([a, b, c, bg])
    assert [x.track_id for x in xs] == ["a", "c", "background"]
    assert events[0]["inputs"] == ["a", "b"]
    assert len(xs[0].clips) == 6
    np.testing.assert_array_equal(xs[0].audio, a.audio + b.audio)
    assert xs[-1] is bg


@pytest.mark.parametrize("other", [((1, 0), (7, 0), (10, 0)), ((9, 0), (11, 0))])
def test_overlap_or_insufficient_independent_evidence_vetoes(other):
    a = track("a", [(1, 0), (3, 0), (5, 0)])
    b = track("b", other)
    assert review([a, b])[1] == []


def test_ambiguous_triangle_cannot_chain_and_fixed_identity_is_preserved():
    ts = [track(str(k), [(k * 6 + s, 0) for s in (0, 2, 4)]) for k in range(3)]
    assert review(ts)[1] == []
    assert review([ts[0], replace(ts[1], speaker_id="registered")])[1] == []
    assert review([ts[0], replace(ts[1], render_mode=RenderMode.REGION_SLICE)])[1] == []


def test_recurrent_dual_agreement_splits_episodes_without_losing_samples():
    t = track("a", [(2 * k, k % 2) for k in range(8)])
    t.audio[-1] = 0.015  # unassigned energy stays in parent
    xs, events = review([t])
    assert len(xs) == 2
    assert events[0]["action"] == "split"
    assert [[c.start_ms for c in x.clips] for x in xs] == [
        [0, 4000, 8000, 12000],
        [2000, 6000, 10000, 14000],
    ]
    np.testing.assert_array_equal(xs[0].audio + xs[1].audio, t.audio)
    assert review([t], limit=1)[1] == []
    assert review_tracks([t], RATE, [embedding, lambda w, r: np.ones(2)], 8)[1] == []


def test_single_short_or_unobserved_turn_does_not_create_identity():
    t = track("a", [(2 * k, 0 if k < 5 else 1) for k in range(6)])
    assert review([t])[1] == []
    mixed = track("a", [(2 * k, k % 2) for k in range(8)])
    mixed = replace(mixed, clips=(*mixed.clips, TimelineClip(21000, 21600)))
    assert review([mixed])[1] == []


def test_rival_blocks_splitting_and_one_model_alone_cannot_merge():
    t = track("a", [(2 * k, k % 2) for k in range(8)])
    r = track("r", [(20, 1), (22, 1), (24, 1)])
    assert review([t, r])[1] == []
    assert not passes_pair((np.asarray([0.98, 0.49]), True, 0.9))


@pytest.mark.parametrize(
    "cfg,reason",
    [
        (DecompositionConfig(num_speakers=2), "disabled_or_fixed_identity"),
        (DecompositionConfig(identity_review="off"), "disabled_or_fixed_identity"),
        (DecompositionConfig(single="vocal"), "disabled_or_fixed_identity"),
        (DecompositionConfig(), "missing_cached_models"),
    ],
)
def test_service_guards_do_not_load_or_download_models(tmp_path, cfg, reason):
    engine = object.__new__(Decomposer)
    engine.config = cfg
    engine._gallery = None
    engine._gallery_warning = ""
    engine._review_embedders = None
    engine.models = SimpleNamespace(campplus=tmp_path / "campplus.onnx")
    ts = [track("a", [(0, 0), (2, 0), (4, 0)])]
    out, meta = engine._review_speaker_tracks(ts)
    assert out is ts and meta["status"] == reason


def test_invalid_mode():
    with pytest.raises(ValueError, match="identity_review"):
        DecompositionConfig(identity_review="unsafe")


def test_masked_embeddings_are_not_evidence_after_dimension_padding():
    masked = np.ma.array([0.5, 0.8], mask=[False, True])
    with pytest.raises(ValueError, match="一维声纹"):
        model_vectors([lambda *_: masked, lambda *_: np.ones(3)], np.zeros(RATE), RATE)
