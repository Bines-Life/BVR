"""说话人日志评测指标的回归测试喵，DER/JER 的坑一个都别想漏过去。"""

from __future__ import annotations

import pytest

from bvr.evaluation import (
    DiarizationTurn,
    diarization_metrics,
    parse_rttm,
    timeline_to_turns,
)


def test_rttm_timeline_and_der_jer(tmp_path) -> None:
    """RTTM 解析、时间线转换和 DER/JER 基本计算要对得上，换名字不影响打分喵。"""
    rttm = tmp_path / "reference.rttm"
    rttm.write_text(
        "SPEAKER file 1 0.0 1.0 <NA> <NA> A <NA> <NA>\n"
        "SPEAKER file 1 1.0 1.0 <NA> <NA> B <NA> <NA>\n",
        encoding="utf-8-sig",
    )
    reference = parse_rttm(rttm)
    # 预测的两个说话人名字和参考完全不同，但覆盖和时间一致，所以应当零错误。
    swapped = [
        DiarizationTurn(0.0, 1.0, "hyp-B"),
        DiarizationTurn(1.0, 2.0, "hyp-A"),
    ]
    perfect = diarization_metrics(reference, swapped, step=0.01)
    assert perfect.der == pytest.approx(0.0)
    assert perfect.jer == pytest.approx(0.0)

    # 只给一半时长，误报和漏检各占一半。
    missing = diarization_metrics(reference, swapped[:1], step=0.01)
    assert missing.der == pytest.approx(0.5, abs=0.01)
    assert missing.jer == pytest.approx(0.5, abs=0.01)

    project = {
        "tracks": [
            {
                "track_id": "speech.speaker_01",
                "kind": "speech",
                "clips": [{"start_ms": 0, "end_ms": 1000}],
            }
        ]
    }
    assert timeline_to_turns(project) == [
        DiarizationTurn(0.0, 1.0, "speech.speaker_01")
    ]


def test_jer_scores_a_split_identity_against_one_reference_speaker() -> None:
    """一个说话人被拆成两条轨时，JER 会记 0.5 的拆分误差喵。"""
    reference = [DiarizationTurn(0, 4, "one")]
    split = [DiarizationTurn(0, 2, "first"), DiarizationTurn(2, 4, "second")]
    scores = diarization_metrics(reference, split)
    assert scores.jer == pytest.approx(0.5)
    assert scores.confusion_rate == pytest.approx(0.5)
    assert scores.false_alarm_rate == 0
    assert scores.speaker_count_error == 1
    assert scores.speaker_count_exact is False
    assert scores.track_purity == pytest.approx(1.0)
    assert scores.track_completeness == pytest.approx(0.5)


def test_diarization_metrics_exposes_merged_track_and_count_error() -> None:
    """两条轨被并成一条时，人数误差和纯度的方向刚好和拆分时相反喵。"""
    reference = [
        DiarizationTurn(0, 2, "first"),
        DiarizationTurn(2, 4, "second"),
    ]
    merged = [DiarizationTurn(0, 4, "one-track")]
    scores = diarization_metrics(reference, merged)
    perfect = diarization_metrics(
        reference,
        [
            DiarizationTurn(0, 2, "x"),
            DiarizationTurn(2, 4, "y"),
        ],
    )

    assert scores.hypothesis_speaker_count == 1
    assert scores.speaker_count_error == 1
    assert scores.speaker_count_exact is False
    assert scores.confusion_rate == pytest.approx(0.5)
    assert scores.track_purity == pytest.approx(0.5)
    assert scores.track_completeness == pytest.approx(1.0)
    assert perfect.speaker_count_exact is True
    assert perfect.track_purity == pytest.approx(1.0)
    assert perfect.track_completeness == pytest.approx(1.0)


def test_jer_uses_best_jaccard_match_independently_of_der() -> None:
    """JER 按最优 Jaccard 匹配单独算，和 DER 的帧错误不是一回事喵。"""
    reference = [DiarizationTurn(0, 2, "one")]
    hypothesis = [DiarizationTurn(0, 10, "long"), DiarizationTurn(0, 1, "short")]
    scores = diarization_metrics(reference, hypothesis)
    assert scores.jer == pytest.approx(0.5)
    assert scores.confusion_rate == 0
    assert scores.false_alarm_rate == pytest.approx(4.5)


def test_jer_only_counts_reference_speakers_with_scored_activity() -> None:
    """只有落在计分区间内、并且没被 collar 和重叠忽略掉的参考说话人才进 JER 分母喵。"""
    first = DiarizationTurn(0, 3, "first")
    second = DiarizationTurn(1, 2, "second")
    third = DiarizationTurn(4, 4.1, "third")
    scores = diarization_metrics(
        [first, second, third], [first], collar=0.1, ignore_overlap=True
    )
    assert scores.reference_speaker_count == 3
    assert scores.der == scores.jer == 0


@pytest.mark.parametrize(
    ("reference", "hypothesis", "collar", "expected_jer"),
    [
        ([], [], 0, 0),
        ([DiarizationTurn(0, 1, "ref")], [], 0, 1),
        ([], [DiarizationTurn(0, 1, "hyp")], 0, 1),
        ([DiarizationTurn(0, 1, "ref")], [DiarizationTurn(0, 1, "hyp")], 0.5, 0),
    ],
)
def test_jer_when_reference_or_hypothesis_has_no_scored_speech(
    reference, hypothesis, collar, expected_jer
) -> None:
    """参考或预测里没有可计分语音时的边界情况，结果只能是 0 或 1 喵。"""
    assert diarization_metrics(reference, hypothesis, collar=collar).jer == expected_jer


def test_frame_center_boundaries_collars_and_duplicate_turns() -> None:
    """帧中心取样、collar 遮蔽和重复 turn 累积都不能把 0 误差搞出来喵。"""
    first = DiarizationTurn(0.5, 4.5, "first")
    other = DiarizationTurn(4.5, 8.5, "second")
    predicted = [DiarizationTurn(0, 4, "one"), DiarizationTurn(4, 8, "two")]
    scores = diarization_metrics([first, first, other], predicted, step=1)
    assert scores.der == scores.jer == 0
    # collar=2 时，4 秒预测区间被完全遮住，误差同样应该归零。
    scores = diarization_metrics([first, first, other], [], step=1, collar=2)
    assert scores.der == scores.jer == 0


def test_diarization_metrics_can_mask_unknown_annotator_spans() -> None:
    """标注者标成不确定的时间段可以用 ignored_intervals 遮掉，不参与计分喵。"""
    reference = [
        DiarizationTurn(0.0, 1.0, "A"),
        DiarizationTurn(1.0, 2.0, "B"),
    ]
    hypothesis = [
        DiarizationTurn(0.0, 1.0, "speaker_0"),
        DiarizationTurn(1.0, 3.0, "speaker_1"),
    ]

    unmasked = diarization_metrics(reference, hypothesis, collar=0.0)
    masked = diarization_metrics(
        reference,
        hypothesis,
        collar=0.0,
        ignored_intervals=[(2.0, 3.0)],
    )

    assert unmasked.der == pytest.approx(0.5)
    assert masked.der == pytest.approx(0.0)
    assert masked.jer == pytest.approx(0.0)
    assert masked.track_completeness == pytest.approx(1.0)
