"""事件必须归到重新出现的那个说话人身上，而不是随便拿来解释缺失的能量喵。"""

from types import SimpleNamespace

import numpy as np

from bvr.decomposer.activity_edges import _gaps, _repeatable
from bvr.decomposer.edge_prompts import _event_response


def test_held_out_cues_must_select_their_own_voice_during_overlap():
    """验证重叠期间留出的线索必须选中它自己那条声源，串台或全零都不算数。"""
    # 正交声源；短争议事件里每条声源都听得见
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
    """验证边界处一小段无关声音不能借整条 track 的高相关度蒙混成可重复事件。"""
    rng = np.random.default_rng(7)
    rate = 1000
    z = np.zeros(2000, dtype="float32")
    z[:1000] = rng.normal(0, 0.2, 1000)
    # 末尾 1830~1920 塞进一小段低幅度的无关信号
    z[1830:1920] = rng.normal(0, 0.06, 90)
    gaps = _gaps(z, ((0, 1.05, 1.0),), rate)
    assert len(gaps) == 1
    lo, hi = gaps[0]
    assert 1750 < lo <= 1830 and 1920 <= hi < 1990
    copies = [z[None].copy() for _ in range(3)]
    assert _repeatable(z, copies, 0, lo, hi)
    # 把最后一个副本的边界段反相，整条相关系数还很高，但局部已经不一致了
    copies[-1][0, lo:hi] *= -1
    assert np.corrcoef(z, copies[-1][0])[0, 1] > 0.95
    assert not _repeatable(z, copies, 0, lo, hi)


def test_failed_event_measurement_preserves_prior_audio_and_clip_bounds(monkeypatch):
    """验证事件测量失败或未被确认时，原音频和 clip 边界原样保留。"""
    from bvr.decomposer import activity_evidence
    from bvr.errors import ModelError

    baseline = [SimpleNamespace(audio=x) for x in (1, 2)]

    def unavailable(*_, **kwargs):
        """模拟可选的目标提取不可用，直接抛 ModelError。"""
        raise ModelError("optional target extraction unavailable")

    monkeypatch.setattr(activity_evidence, "propose_edges", unavailable)
    assert activity_evidence.checked_edges(None, None, [], baseline, []) is baseline
    proposed = [SimpleNamespace(audio=x) for x in (3, 4)]
    monkeypatch.setattr(activity_evidence, "propose_edges", lambda *_, **kw: proposed)
    monkeypatch.setattr(activity_evidence, "confirms_activity", lambda *_: False)
    assert activity_evidence.checked_edges(None, None, [], baseline, []) is baseline
