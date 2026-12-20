from types import SimpleNamespace

import numpy as np
import pytest

from bvr import DecompositionConfig
from bvr.audio import MasterAudio
from bvr.decomposer import crowded_vocal_bus as bus
from bvr.separation.variable_count import MODEL_ID, VariableCountSeparator


def test_missing_or_damaged_local_assets_do_not_import_or_fetch_a_model(
    tmp_path, monkeypatch
):
    from bvr.separation import variable_count

    model = VariableCountSeparator(tmp_path)
    x = np.ones(32000, dtype="float32")
    assert not model.available and model.separate(x) is None
    folder = tmp_path / MODEL_ID
    folder.mkdir()
    (folder / "config.yaml").write_bytes(b"other config")
    (folder / "model.pt").write_bytes(b"other weights")
    monkeypatch.setattr(variable_count, "find_spec", lambda name: object())
    assert model.available and model.separate(x) is None and not model.available


@pytest.mark.parametrize(
    "reason", ["one voice", "sung region", "local music", "stereo", "known count"]
)
def test_no_variable_inference_without_positive_dialogue_evidence(reason, monkeypatch):
    rate = 16000
    rng = np.random.default_rng(32)
    x = rng.normal(0, 0.1, 4 * rate).astype("float32")
    bed = x * 0.03
    if reason == "local music":
        bed[rate : rate + rate // 6] = x[rate : rate + rate // 6]
    state = SimpleNamespace(
        route="turn_grouping",
        speech_intervals=((0, 4),),
        vocal_music_intervals=((0, 1),) if reason == "sung region" else (),
        unclassified_intervals=(),
        accompaniment_scaled=bed,
    )
    model = SimpleNamespace(
        available=True, separate=lambda _: pytest.fail("ran optional separator")
    )
    engine = SimpleNamespace(
        config=DecompositionConfig(
            refine_crowded_speech=True,
            num_speakers=4 if reason == "known count" else -1,
        ),
        _music_first_state=state,
        sample_rate=rate,
        _gallery=None,
        _variable_count=model,
        _blind_separator=model,
        _pair_separator=model,
        _wideband=model,
        _diarizer=object(),
        _semantic=object(),
    )
    samples = np.stack((x, -x), axis=-1) if reason == "stereo" else x[:, None]
    monkeypatch.setattr(
        bus,
        "contains_two_voices",
        lambda *_: (
            False
            if reason == "one voice"
            else pytest.fail("invalid scene reached overlap check")
        ),
    )
    guides = [SimpleNamespace(speaker_id=None, identity_ambiguous=False)]
    assert (
        bus.recover_crowded_bus(
            engine, MasterAudio(samples, rate), x, guides, bed, decoded=x, gain=1.0
        )
        is None
    )


def test_pair_repair_keeps_outside_voices_and_never_queries_the_bed():
    rate = 16000
    rng = np.random.default_rng(3)
    voices = rng.normal(0, 0.1, (4, rate)).astype("float32")
    dry = voices.sum(0)
    seeds = voices.copy()
    seeds[0] = 0.9 * voices[0] + 0.1 * voices[1]
    seeds[1] = voices[0] + voices[1] - seeds[0]

    def separate(query):
        np.testing.assert_allclose(query, voices[:2].sum(0), atol=2e-7)
        return voices[[1, 0]]

    gen = bus._repairs(dry, seeds, SimpleNamespace(separate=separate))
    next(gen)
    np.testing.assert_array_equal(next(gen), voices)


def test_quiet_music_cannot_be_spent_on_a_speaker_even_for_one_phrase():
    rate = 16000
    rng = np.random.default_rng(14)
    speech, bed = rng.normal(0, 0.07, (2, 4 * rate)).astype("float32")
    bed *= 0.04
    mix = speech + bed
    assert bus._quiet_accompaniment(mix, bed, rate)
    assert bus._retains_accompaniment(bed, bed, mix, rate)
    erased = bed.copy()
    erased[rate : rate + rate // 2] = 0
    assert not bus._retains_accompaniment(bed, erased, mix, rate)


@pytest.mark.parametrize(
    "problem", [None, "second speaker", "second waveform", "only one half"]
)
def test_merge_requires_the_same_waveform_and_one_audible_person(problem):
    from bvr.decomposer.duplicate_proposal import combine_duplicate

    rate = 16000
    rng = np.random.default_rng(38)
    voices = rng.normal(0, 0.08, (5, rate * 3)).astype("float32")
    a, b = voices[-2:]
    parts = np.stack([*voices[:3], 0.6 * a + 0.11 * b, 0.4 * a - 0.11 * b])
    mix = parts.sum(0)
    if problem == "only one half":
        parts[-1, : rate * 3 // 2] = b[: rate * 3 // 2]
        mix = parts.sum(0)

    def segment(signals, offset):
        labels = np.zeros((1, 150, 3))
        labels[0, :, 0] = 1
        if problem == "second speaker":
            labels[0, 40:70, 1] = 1
        return labels, np.arange(150) * 320, 0.02

    def separate(q):
        if problem == "second waveform":
            return np.stack((0.65 * q, 0.35 * q))
        return np.stack((np.zeros_like(q), q))

    e = SimpleNamespace(
        sample_rate=rate,
        _diarizer=SimpleNamespace(local_activity=segment),
        _pair_separator=SimpleNamespace(separate=separate),
    )
    ans = combine_duplicate(e, mix, parts)
    if problem is None:
        np.testing.assert_allclose(ans, voices[:4], atol=6e-8)
    else:
        assert ans is None
