"""离线普通话残差试听 benchmark 的防回退对照用例喵。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np


def test_a_repeated_copy_must_predict_disjoint_audio(monkeypatch):
    """重复片段必须能预测出互不重叠的音频，落在保护帧里的巧合一致不算证据。"""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from residual_copy_mask import copy_estimate, held_out_coherence

    # guard 区的帧和 query 块用到的采样重叠，只在这些帧上一致撑不起一次修正。
    h = np.zeros((9, 48), np.complex64)
    h[:, 13:27] = 1
    assert not np.any(held_out_coherence(h, h)[:, 16:24])
    rng = np.random.default_rng(12)
    speaker, bed = rng.standard_normal((2, 16000)).astype("float32") * 0.04
    # 前 1800 采样静音，拿来检查估计结果有没有往静音区乱填。
    speaker[:1800] = 0
    assert copy_estimate(speaker, bed) is None
    assert copy_estimate(speaker, bed - speaker) is None
    # 主人轨里已经混了一点同一个歌手的声音，但背景里完全没有主人，也不足以放行。
    singer = rng.standard_normal(16000).astype("float32") * 0.04
    assert copy_estimate(speaker + 0.2 * singer, 0.8 * singer + bed) is None
    copy = copy_estimate(speaker, speaker + 0.35 * bed)
    assert copy is not None and not np.any(copy[:1800])
    # 估计出来的片段要和主人轨正相关，符号反了就是抄错方向了。
    assert np.dot(copy, speaker) > 0


def test_a_single_track_is_never_an_audition_candidate(monkeypatch):
    """只有一条轨的时候没有对手可挪，试听预览必须原样返回、不做任何编辑。"""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from mandarin_residual_preview import preview

    bg = np.ones(16000, np.float32)
    tracks = [object()]
    out, left, edits = preview(
        SimpleNamespace(_music_first_state=object()), bg, tracks, bg
    )
    # 返回的必须还是原来那两个对象，edits 也要为空。
    assert out is tracks and left is bg and not edits
