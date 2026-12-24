"""校验 AMI 会议实验里 `activity_metrics` 的 solo 打分逻辑喵。"""

from pathlib import Path

import numpy as np


def test_meeting_score_counts_duplicates_missing_speakers_and_false_solos(monkeypatch):
    """验证重复轨、缺失说话人和虚假 solo 都会被扣分，只有对得上的配置才能拿满分。"""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from ami_meeting_trials import activity_metrics

    # 2 段 × 4 帧的二值标签：第 0 帧只有 1 号在说话，第 2 帧两人重叠喵。
    labels = np.array([[1, 0, 1, 0], [0, 1, 1, 0]], dtype=bool)
    # 每帧拉成 320 个采样点，乘 0.1 只是给单人音轨一点振幅。
    voices = np.repeat(labels, 320, axis=1).astype("float32") * 0.1
    mix = voices.sum(0)
    # 轨道顺序反过来也该识别成同一个人，打分必须还是满分。
    assert activity_metrics(mix, voices[::-1], labels)["solo_macro_f1"] == 1
    # 两条轨都给完整混音，等于没有分离出 solo，F1 应归零；但重叠计数仍一致喵。
    dup = activity_metrics(mix, [mix, mix], labels)
    assert dup["solo_macro_f1"] == 0 and dup["overlap_count_agreement"] == 1
    assert activity_metrics(mix, [], labels)["solo_macro_f1"] == 0
    # 第 2 帧偷偷多塞进 2 号的声音，制造一个本不该存在的 solo，分数只能落在中间。
    bad = voices.copy()
    bad[1, -320:] = 0.1
    assert 0 < activity_metrics(mix, bad, labels)["solo_macro_f1"] < 1
