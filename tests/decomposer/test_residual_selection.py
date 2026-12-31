"""常规前端的候选超额时，保护已有说话人与盲剥离里的弱声。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, EngineConfig
from bvr.decomposer.residual_selection import recover_displaced_speaker
from bvr.decomposer.types import _ConventionalState, _SpeechCandidate
from bvr.errors import BvrError

RATE = 16_000


@pytest.fixture
def crowded():
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=2)
    engine._engine_config = EngineConfig()
    engine._extractor = object()
    engine._gallery = None
    engine._semantic = SimpleNamespace(
        assess=lambda *_: SimpleNamespace(speech_probability=0.01, speech_events=(1,))
    )
    engine._segmenter = SimpleNamespace(segments=lambda *_: [])
    engine._stem_identity_views = lambda c: np.stack([c.embedding, c.embedding])

    rng = np.random.default_rng(13)
    t = np.arange(6 * RATE) / RATE
    rumble = (0.03 * np.sin(2 * np.pi * 16 * t) * np.hanning(len(t))).astype("f")
    voices = np.eye(3, dtype=np.float32)

    def track(start, end, index):
        y = np.zeros_like(rumble)
        y[start * RATE : end * RATE] = rng.normal(0, 0.05, (end - start) * RATE)
        return _SpeechCandidate(
            y,
            ((start, end, 0.99),),
            voices[index],
            0.99,
            ("sepformer:sepformer_3mix",),
            cluster_id=index,
            cluster_similarity=0.8,
            competitor_similarity=0.15,
        )

    first, second = track(0, 5, 0), track(1, 4, 1)
    peel = _SpeechCandidate(
        rumble,
        ((0, 6, 0.99),),
        voices[2],
        0.99,
        ("voxlock:blind_peel",),
        cluster_id=2,
    )
    state = _ConventionalState(
        mixture_scaled=first.audio + second.audio + peel.audio,
        residual=np.zeros_like(rumble),
        candidates=[first, second, peel],
        warnings=[],
        diarization=None,
        estimated_target=2,
        target_count=2,
        reference_diarization=None,
        prototypes=dict(enumerate(voices)),
        diarization_cluster_ids={0, 1},
        next_cluster_id=3,
        covered_clusters={1},
        mismatch_rejections=0,
        crosstalk_fallbacks=0,
        frontend_candidates=[first, second],
        allow_voxlock_residual=True,
        prefer_diarization_extraction=False,
    )
    return engine, state, first, second, peel


@pytest.mark.parametrize("pruned", [False, True])
def test_only_unrestored_pruning_requests_a_background_check(crowded, pruned):
    engine, state, first, second, peel = crowded
    engine.config = replace(engine.config, num_speakers=2)
    engine._assign_known_identities = lambda tracks: []
    if not pruned:
        state.candidates = [first, second]
    before = state.residual.copy()
    selected, residual, _ = engine._finalize_conventional_candidates(state)
    assert len(selected) == 2
    assert engine._review_pruned_background is pruned
    assert any(c is peel for c in selected) is pruned
    np.testing.assert_array_equal(residual, before)


@pytest.mark.parametrize("reverse", [False, True])
def test_anonymous_selection_restores_second_voice_before_identity(crowded, reverse):
    engine, state, first, second, peel = crowded
    if reverse:
        state.candidates.reverse()
        state.frontend_candidates.reverse()
    before = [(c.audio.copy(), c.clips) for c in (first, second, peel)]
    seen = []

    def identities(tracks):
        seen.extend(tracks)
        return []

    engine._assign_known_identities = identities
    selected, residual, _ = engine._finalize_conventional_candidates(state)
    assert len(selected) == len(seen) == 2
    assert not engine._review_pruned_background
    assert selected[0] is first and selected[1].audio is second.audio
    assert selected[1].origins == (*second.origins, "sepformer:residual_review")
    assert seen[0] is first and seen[1] is selected[1]
    assert residual.dtype == np.float32 and residual.flags.c_contiguous
    np.testing.assert_allclose(residual, peel.audio, atol=5e-8)
    for c, (y, clips) in zip((first, second, peel), before):
        np.testing.assert_array_equal(c.audio, y)
        assert c.clips == clips


@pytest.mark.parametrize(
    "config",
    [
        {"max_speakers": 1},
        {"max_speakers": 3},
        {"max_speakers": 8},
        {"num_speakers": 2},
        {"continuous_sepformer_stems": True},
        {"gallery_guided": True},
        {"enable_crosstalk_gating": False},
        {"enforce_extraction_consistency": False},
    ],
)
def test_no_extra_model_work_on_other_routes(crowded, config):
    engine, s, first, _, peel = crowded
    engine.config = replace(engine.config, **config)
    engine._semantic.assess = lambda *_: pytest.fail("unexpected tagger call")
    engine._stem_identity_views = lambda *_: pytest.fail("unexpected embedding call")
    assert recover_displaced_speaker(engine, s, [peel, first]) is None


@pytest.mark.parametrize(
    "variant",
    [
        "two_only",
        "more_speakers",
        "unknown_prototype",
        "ambiguous",
        "uncovered",
        "missing_prototype",
        "peel_from_prototype",
        "combined",
        "recovered_seed",
        "not_a_seed",
        "weak_match",
        "same_voice",
        "same_wave",
        "echo",
        "unstable",
        "nonfinite",
        "already_explained",
        "negative_gain",
        "missing_semantics",
        "no_semantic_results",
        "noisy_model",
        "semantic_speech",
        "vad",
        "score_error",
    ],
)
def test_conflicts_or_incomplete_evidence_leave_current_selection(crowded, variant):
    engine, s, first, second, peel = crowded
    if variant == "two_only":
        s.candidates.pop(1)
    elif variant == "more_speakers":
        s.estimated_target = 3
    elif variant == "unknown_prototype":
        s.diarization_cluster_ids = {0, 2}
    elif variant == "ambiguous":
        other = replace(second)
        s.frontend_candidates.append(other)
        s.candidates.append(other)
    elif variant == "uncovered":
        s.covered_clusters.clear()
    elif variant == "missing_prototype":
        s.prototypes.pop(1)
    elif variant == "peel_from_prototype":
        peel.cluster_id = 1
    elif variant == "combined":
        peel.origins += first.origins
    elif variant == "recovered_seed":
        second.origins += ("sepformer:voiceprint_recovery",)
    elif variant == "not_a_seed":
        s.frontend_candidates = [first]
    elif variant == "weak_match":
        second.embedding = np.array([0.50, 0.51, 0.0])
    elif variant == "same_voice":
        engine._stem_identity_views = lambda _: np.stack([first.embedding] * 2)
    elif variant in ("same_wave", "echo"):
        second.audio = -np.roll(first.audio, 0 if variant == "same_wave" else 2000)
        s.mixture_scaled = first.audio + second.audio + peel.audio
    elif variant == "unstable":
        engine._stem_identity_views = lambda _: None
    elif variant == "nonfinite":
        engine._stem_identity_views = lambda _: np.full((2, 3), np.nan)
    elif variant == "already_explained":
        s.mixture_scaled = first.audio + peel.audio
    elif variant == "negative_gain":
        s.mixture_scaled = first.audio - second.audio + peel.audio
    elif variant == "missing_semantics":
        engine._semantic = None
    elif variant == "no_semantic_results":
        engine._semantic.assess = lambda *_: SimpleNamespace(speech_events=())
    elif variant == "noisy_model":
        engine._semantic.assess = lambda *_: SimpleNamespace(
            speech_events=(1,), speech_probability=np.nan
        )
    elif variant == "semantic_speech":
        engine._semantic.assess = lambda *_: SimpleNamespace(
            speech_events=(1,), speech_probability=0.85
        )
    elif variant == "vad":
        engine._segmenter.segments = lambda *_: [object()]
    elif variant == "score_error":

        def bad(*_):
            raise BvrError("unavailable")

        engine._semantic.assess = bad
    else:
        raise AssertionError(variant)
    assert recover_displaced_speaker(engine, s, [first, peel]) is None


@pytest.mark.parametrize("kind", ["low_voice", "dc_voice", "short", "last", "sibilant"])
def test_never_discard_active_weak_or_low_pitch_peel(crowded, kind):
    engine, s, first, _, peel = crowded
    t = np.arange(len(peel.audio)) / RATE
    if kind == "low_voice":
        peel.audio = (0.02 * np.sin(2 * np.pi * 62 * t)).astype("f")
    elif kind == "dc_voice":
        peel.audio = (0.05 + 0.002 * np.sin(2 * np.pi * 160 * t)).astype("f")
    else:
        n = round(0.18 * RATE)
        start = {"short": 2000, "last": len(t) - n, "sibilant": 3 * RATE}[kind]
        freq = 4800 if kind == "sibilant" else 240
        peel.audio[start : start + n] += 0.022 * np.sin(2 * np.pi * freq * t[:n])
    assert recover_displaced_speaker(engine, s, [first, peel]) is None


@pytest.mark.parametrize("frequency,amplitude", [(400, 0.003), (1400, 0.0005)])
def test_low_rumble_must_not_hide_periodic_weak_syllables(
    crowded, frequency, amplitude
):
    engine, s, first, _, peel = crowded
    t = np.arange(round(0.15 * RATE)) / RATE
    start = 3 * RATE
    voice = amplitude * np.sin(2 * np.pi * frequency * t)
    peel.audio[start : start + len(t)] += voice
    s.mixture_scaled[start : start + len(t)] += voice
    assert recover_displaced_speaker(engine, s, [peel, first]) is None


def test_coincident_speech_in_a_local_window_blocks_replacement(crowded):
    engine, s, first, _, peel = crowded
    n = round(0.18 * RATE)
    start = 3 * RATE
    noise = np.random.default_rng(9).normal(0, 0.004, n)
    peel.audio[start : start + n] += noise
    s.mixture_scaled[start : start + n] += noise
    # 仅静音缺口检查时会漏掉与两条原始轨同时出现的短语。
    engine._semantic.assess = lambda x, _: SimpleNamespace(
        speech_events=(1,), speech_probability=0.9 if len(x) == RATE // 2 else 0.01
    )
    assert recover_displaced_speaker(engine, s, [first, peel]) is None


@pytest.mark.parametrize(
    "offset,short",
    [(i, False) for i in (0, 1, 79, 160, 319)] + [(64, True), (80, True)],
)
def test_rapid_pitch_change_under_rumble_keeps_quiet_interjection(
    crowded, offset, short
):
    engine, state, first, _, peel = crowded
    # 基音与第八次谐波同步上升，单独看长窗时相位变化掩盖相关。
    # 40 ms 短音节恰好跨过 10 ms 网格的两帧，粗步长会漏掉它。
    if short:
        hz = np.linspace(190, 230, RATE // 25)
        level = 0.00025
    else:
        hz = np.linspace(150, 230, RATE // 5)
        level = 0.0002
    start = 2 * RATE + offset
    phase = 2 * np.pi * np.cumsum(hz) / RATE
    voice = level * (np.sin(phase) + np.sin(8 * phase)) * np.hanning(len(hz))
    peel.audio[start : start + len(hz)] += voice
    state.mixture_scaled[start : start + len(hz)] += voice
    assert recover_displaced_speaker(engine, state, [peel, first]) is None
