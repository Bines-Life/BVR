"""An event must belong to a returning speaker, not simply explain missing energy."""

from types import SimpleNamespace

import numpy as np

from bvr.decomposer.activity_edges import _gaps, _repeatable
from bvr.decomposer.edge_prompts import _event_response


def test_held_out_cues_must_select_their_own_voice_during_overlap():
    # Orthogonal sources; each is audible during the short disputed event.
    a, b = np.linalg.qr(np.random.default_rng(12).normal(size=(240, 2)))[0].T
    sources = np.stack([a, b])
    event = (0, 60, 108)
    assert _event_response(sources, a, event, 0, [0.98, 0.05])
    assert _event_response(sources, b, event, 1, [0.04, 0.94])
    assert not _event_response(sources, a + b, event, 1, [0.04, 0.94])
    assert not _event_response(sources, b, event, 0, [0.98, 0.05])
    assert not _event_response(sources, np.zeros_like(a), event, 1, [0.0, 0.0])
    assert not _event_response(np.stack([a, a]), a, event, 0, [0.98, 0.02])


def test_unrelated_sound_at_one_boundary_cannot_borrow_whole_track_agreement():
    rng = np.random.default_rng(7)
    rate = 1000
    z = np.zeros(2000, dtype="float32")
    z[:1000] = rng.normal(0, 0.2, 1000)
    z[1830:1920] = rng.normal(0, 0.06, 90)
    gaps = _gaps(z, ((0, 1.05, 1.0),), rate)
    assert len(gaps) == 1
    lo, hi = gaps[0]
    assert 1750 < lo <= 1830 and 1920 <= hi < 1990
    copies = [z[None].copy() for _ in range(3)]
    assert _repeatable(z, copies, 0, lo, hi)
    copies[-1][0, lo:hi] *= -1
    assert np.corrcoef(z, copies[-1][0])[0, 1] > 0.95
    assert not _repeatable(z, copies, 0, lo, hi)


def test_failed_event_measurement_preserves_prior_audio_and_clip_bounds(monkeypatch):
    from bvr.decomposer import activity_evidence
    from bvr.errors import ModelError

    baseline = [SimpleNamespace(audio=x) for x in (1, 2)]

    def unavailable(*_, **kwargs):
        raise ModelError("optional target extraction unavailable")

    monkeypatch.setattr(activity_evidence, "propose_edges", unavailable)
    assert activity_evidence.checked_edges(None, None, [], baseline, []) is baseline
    proposed = [SimpleNamespace(audio=x) for x in (3, 4)]
    monkeypatch.setattr(activity_evidence, "propose_edges", lambda *_, **kw: proposed)
    monkeypatch.setattr(activity_evidence, "confirms_activity", lambda *_: False)
    assert activity_evidence.checked_edges(None, None, [], baseline, []) is baseline
