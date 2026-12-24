"""校验 AMI 麦克风打分不会给对不上的人或毫不相干的头戴麦悄悄算分喵。"""

from pathlib import Path

import numpy as np


def test_unmatched_speakers_and_unrelated_headsets_are_not_silently_scored(monkeypatch):
    """验证缺人、轨与人错配、以及无关录音都会被标成不可用，只有正确配对才算数。"""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from score_ami_microphones import microphone_scores

    rng = np.random.default_rng(8)
    n = 64000
    # 两路轻度高斯噪声当作两个人的原始麦克风信号。
    u, v = rng.normal(0, 0.1, (2, n))
    # u 只管前半段，v 从 16000 之后才出声，靠这个时间掩码区分两人。
    a = np.arange(n) < 48000
    b = np.arange(n) > 16000
    u *= a
    v *= b
    mix = u + 0.6 * v
    m = {"A": (u, a), "B": (v, b)}
    # 只给混音不给分轨，根本判不了谁是谁，usable 必须是假的。
    assert not microphone_scores(mix, [mix], ["A"], m)["usable"]
    # 把 B 换成完全无关的噪声，B 就失去可信度，整体也不能算可用。
    unrelated = {**m, "B": (rng.normal(0, 0.1, n) * b, b)}
    assert not microphone_scores(mix, [mix], ["A", "B"], unrelated)["usable"]
    # 只交上 u 这一条，顺序写着 B、A：B 应判成 None，A 的 SI-SDR 高得离谱才对喵。
    result = microphone_scores(mix, [u], ["B", "A"], m)
    assert result["usable"] and result["people"]["B"] is None
    assert result["people"]["A"]["overlap_si_sdr"] > 50
