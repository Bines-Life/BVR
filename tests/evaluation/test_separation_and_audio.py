"""评测分离相关的基础工具：SI-SDR、置换匹配、投影串扰、SNR 混音与房间响应喵。杂鱼主人改坏这些底层函数的话，上面的指标全都会跟着歪掉哦。"""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from bvr.evaluation import (
    apply_room_response,
    discover_room_responses,
    librimix_manifest,
    load_room_response,
    mix_at_snr,
    permutation_metrics,
    projection_cross_talk_db,
    si_sdr,
)


def test_si_sdr_is_high_for_scaled_reference_and_low_for_noise() -> None:
    """验证缩放后的参考信号 SI-SDR 很高，而纯噪声的 SI-SDR 为负。"""
    time = np.arange(16000, dtype=np.float32) / 16000
    reference = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    assert si_sdr(reference * 0.4, reference) > 50
    noise = np.random.default_rng(1).standard_normal(16000).astype(np.float32)
    assert si_sdr(noise, reference) < 0


def test_permutation_metrics_matches_swapped_estimates() -> None:
    """验证估计顺序被打乱时，置换匹配能找回正确分配并带来提升。"""
    time = np.arange(32000, dtype=np.float32) / 16000
    first = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    second = np.sin(2 * np.pi * 440 * time).astype(np.float32)
    mixture = first + second
    score, baseline, improvement, _, _, assignment = permutation_metrics(
        mixture,
        [second * 0.5, first * 0.7],
        [first, second],
        compute_audio_metrics=False,
    )
    assert assignment == (1, 0)
    assert score > baseline
    assert improvement > 10


def test_projection_cross_talk_db_measures_other_speaker_leakage() -> None:
    """验证 `projection_cross_talk_db` 能测出他人泄漏，单轨输入时返回 `None`。"""
    time = np.arange(16000, dtype=np.float32) / 16000
    first = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    second = np.sin(2 * np.pi * 440 * time).astype(np.float32)
    clean = projection_cross_talk_db([first, second], [first, second], (0, 1))
    leaky = projection_cross_talk_db(
        [first + 0.1 * second, second], [first, second], (0, 1)
    )
    mixture = projection_cross_talk_db(
        [first + second, first + second], [first, second], (0, 1)
    )

    assert clean[0] is not None and clean[0] < -50
    assert clean[1] is not None and clean[1] < -50
    assert leaky[0] == pytest.approx(-20.0, abs=0.5)
    assert leaky[1] is not None and leaky[1] < -50
    assert mixture[0] == pytest.approx(0.0, abs=0.5)
    assert projection_cross_talk_db([first], [first], (0,)) == (None,)


def test_mix_at_snr_hits_requested_ratio() -> None:
    """验证 `mix_at_snr` 的实际 SNR 落在请求值附近，且残差等于缩放后的噪声。"""
    time = np.arange(16000, dtype=np.float32) / 16000
    source = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    noise = np.random.default_rng(2).standard_normal(16000).astype(np.float32)
    mixture, scaled = mix_at_snr(source, noise, 6.0)
    residual = mixture - source
    measured = 10 * np.log10(np.mean(source**2) / np.mean(residual**2))
    assert measured == pytest.approx(6.0, abs=0.1)
    np.testing.assert_allclose(residual, scaled, atol=1e-5)


def test_load_room_response_selects_channel_and_normalizes(tmp_path) -> None:
    """验证房间响应按指定声道读取、归一化到单位能量，越界声道会报错。"""
    path = tmp_path / "stereo-rir.wav"
    stereo = np.array([[1.0, 3.0], [-1.0, -3.0]], dtype=np.float32)
    sf.write(path, stereo, 16000, subtype="FLOAT")

    response = load_room_response(path, channel=1)

    np.testing.assert_allclose(response, [1.0, -1.0], atol=1e-6)
    assert response.dtype == np.float32
    assert float(np.sqrt(np.mean(response**2))) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="声道"):
        load_room_response(path, channel=2)


def test_apply_room_response_retains_full_reverberation_tail() -> None:
    """验证卷积后保留完整混响尾部，能量为零的响应会被拒绝。"""
    dry = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    response = np.array([1.0, 0.5], dtype=np.float32)

    wet = apply_room_response(dry, response)

    assert len(wet) == len(dry) + len(response) - 1
    np.testing.assert_allclose(wet, [1.0, 0.5, 0.0, 0.0], atol=1e-6)
    with pytest.raises(ValueError, match="能量为零"):
        apply_room_response(dry, np.zeros_like(response))


def test_discover_room_responses_is_sorted_and_validates_directory(tmp_path) -> None:
    """验证房间响应目录只收音频扩展名、结果排序，空目录或不存在目录会报错。"""
    for name in ("b.WAV", "a.flac", "notes.txt"):
        (tmp_path / name).write_bytes(b"placeholder")

    assert [path.name for path in discover_room_responses(tmp_path)] == [
        "a.flac",
        "b.WAV",
    ]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="没有"):
        discover_room_responses(empty)
    with pytest.raises(ValueError, match="不存在"):
        discover_room_responses(tmp_path / "missing")


def test_librimix_manifest_discovers_standard_layout(tmp_path) -> None:
    """验证 `librimix_manifest` 能按标准 LibriMix 目录结构拼出样本与参考列表。"""
    directory = tmp_path / "wav16k" / "min" / "test"
    for name in ("mix_both", "s1", "s2"):
        (directory / name).mkdir(parents=True)
    for name in ("mix_both", "s1", "s2"):
        (directory / name / "sample.wav").write_bytes(b"placeholder")
    cases = librimix_manifest(tmp_path, subset="test", mode="min")
    assert len(cases) == 1
    assert cases[0].case_id == "sample"
    assert len(cases[0].references) == 2


def test_load_jsonl_manifest_is_serializable(tmp_path) -> None:
    """验证带 BOM 的 JSONL manifest 能被解析成用例对象。"""
    path = tmp_path / "manifest.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "x",
                "mixture": "mix.wav",
                "references": ["s1.wav", "s2.wav"],
                "overlap_ratio": 0.4,
            }
        )
        + "\n",
        encoding="utf-8-sig",
    )
    from bvr.evaluation import load_separation_manifest

    cases = load_separation_manifest(path)
    assert cases[0].case_id == "x"
    assert cases[0].overlap_ratio == 0.4


@pytest.mark.parametrize("estimate_count", [3, 6])
def test_five_reference_assignment_matches_exhaustive_optimum(estimate_count):
    """验证五条参考轨时，置换匹配结果与穷举最优目标一致。"""
    from itertools import permutations

    rng = np.random.default_rng(52)
    refs = rng.standard_normal((5, 160)).astype("float32")
    estimates = rng.normal(size=(estimate_count, 5)) @ refs
    _, _, _, _, _, order = permutation_metrics(
        refs.sum(0), list(estimates), list(refs), compute_audio_metrics=False
    )
    # 估计轨不足五条时补上静音占位，凑齐和参考轨一样的候选池喵。
    padded = list(estimates) + [np.zeros_like(refs[0])] * max(0, 5 - estimate_count)
    scores = [[si_sdr(e.astype("float32"), r) for e in padded] for r in refs]

    def objective(indices):
        """把每个参考轨配到的分数加起来，作为穷举比较的目标值。"""
        return sum(row[k] for row, k in zip(scores, indices, strict=True))

    assert len(set(order)) == len(refs)
    assert objective(order) == pytest.approx(
        max(map(objective, permutations(range(len(padded)), 5)))
    )
