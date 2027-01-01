"""同一份声纹真值在 SDK、文件读取和评测入口必须有相同含义。"""

from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from bvr import VoiceprintEngine, cli, compute_calibration
from bvr.errors import CalibrationError
from bvr.evaluation import (
    SpeakerTrial,
    evaluate_speaker_trials,
    load_trial_list,
    min_dcf,
)


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8-sig", newline="")
    return path


@pytest.mark.parametrize(
    "positive,negative",
    [
        (True, False),
        (np.bool_(True), np.bool_(False)),
        (np.uint32(1), np.int8(0)),
        (1.0, np.float32(0)),
        ("1", "0"),
        ("True", "False"),
        (" YES ", " No "),
        ("same", "Different"),
        ("target", "nontarget"),
        ("TARGET", "NON-TARGET"),
    ],
)
def test_one_truth_table_and_one_pass_iterators(positive, negative):
    scores = [0.95, 0.1, 0.1]
    labels = [positive, negative, False]
    expected = compute_calibration(scores, [True, False, False])
    assert compute_calibration(iter(scores), iter(labels)) == expected
    assert min_dcf(iter(scores), iter(labels)) == (0.0, 0.95)
    engine = object.__new__(VoiceprintEngine)
    engine.pair_similarity = Mock(side_effect=scores)
    assert engine.calibrate(("a", "b", value) for value in labels) == expected
    trials = [SpeakerTrial(Path("a"), Path("b"), value) for value in labels]
    report = evaluate_speaker_trials(trials, Mock(side_effect=scores))
    assert report.positives == 1 and report.negatives == 2
    assert report.eer == report.min_dcf == 0
    assert [s.same for s in report.trials] == [True, False, False]
    assert all(type(s.same) is bool for s in report.trials)


@pytest.mark.parametrize(
    "invalid",
    [
        2,
        -1,
        0.5,
        np.nextafter(1.0, 0.0),
        np.nan,
        np.inf,
        np.timedelta64(1, "ns"),
        0j,
        np.array(1),
        [1],
        None,
        "",
        "treu",
        "speaker",
        "2",
        "negative",
    ],
)
def test_unknown_labels_never_reach_their_scorer(invalid):
    engine = object.__new__(VoiceprintEngine)
    engine.pair_similarity = Mock()
    with pytest.raises(CalibrationError):
        engine.calibrate([("a", "b", invalid)])
    engine.pair_similarity.assert_not_called()
    scorer = Mock()
    trial = SpeakerTrial(Path("a"), Path("b"), invalid)
    with pytest.raises(CalibrationError):
        evaluate_speaker_trials([trial], scorer)
    scorer.assert_not_called()
    for metric in (compute_calibration, min_dcf):
        with pytest.raises(CalibrationError):
            metric([0.9, 0.2, 0.1], [True, False, invalid])


@pytest.mark.parametrize(
    "scores,labels",
    [
        ([], []),
        ([1, 2], [True, True]),
        ([0.5], [1, 0]),
        ([0.2, 0.4, 0.6], [0, 1]),
        ([[0.9], [0.1]], [1, 0]),
        (memoryview(np.array([[0.9], [0.1]])), [1, 0]),
        ([0.9, 0.1], memoryview(np.array([[1], [0]]))),
        ([0.9, 0.1], np.array([[1], [0]])),
        (np.array(0.5), [1, 0]),
        ([1, 0], np.array(1)),
        ([1, 0], "10"),
        ("10", [1, 0]),
        ([np.nan, 0], [1, 0]),
        ([1, -np.inf], [1, 0]),
        ([10**400, 0], [1, 0]),
        ([True, False], [0, 1]),
        ([1, np.bool_(False)], [0, 1]),
        (["0.3", 0.4], [0, 1]),
        ([1, np.complex64(1)], [0, 1]),
        ([1, np.array(0.4)], [0, 1]),
        ([np.timedelta64(1, "ns"), 1], [0, 1]),
    ],
)
def test_never_broadcast_or_silently_convert_invalid_scores(scores, labels):
    for metric in (compute_calibration, min_dcf):
        with pytest.raises(CalibrationError):
            metric(scores, labels)


def test_trial_scorer_must_return_a_real_scalar():
    pairs = [SpeakerTrial(Path("a"), Path("b"), v) for v in [True, False]]
    for invalid in (False, np.array(0.95), np.array([0.95]), np.nan):
        with pytest.raises(CalibrationError):
            evaluate_speaker_trials(pairs, Mock(side_effect=[invalid, 0.1]))


def test_tied_scores_keep_eer_auc_far_and_dcf_threshold_choices():
    scores = [0.9, 0.9, 0.4, 0.4]
    labels = [1, 0, 1, 0]
    none = compute_calibration(scores, labels, target_far=0)
    assert none.eer == none.auc == 0.5
    assert none.eer_threshold == 0.9 and none.threshold_at_target_far is None
    all_allowed = compute_calibration(scores, labels, target_far=1)
    assert all_allowed.threshold_at_target_far == 0.4
    assert all_allowed.tar_at_target_far == 1
    assert min_dcf(scores, labels, p_target=0.5) == (1, 1.9)
    assert min_dcf(scores, labels, p_target=1) == (0, 0.4)


def test_bad_rates_costs_and_unrepresentable_endpoint():
    args = ([0.9, 0.1], [True, False])
    for value in (
        True,
        np.nan,
        -1,
        1.1,
        np.inf,
        "0.1",
        np.array(0.5),
        Fraction(2**55 + 1, 2**55),
        Fraction(-1, 2**2000),
    ):
        with pytest.raises(CalibrationError):
            compute_calibration(*args, target_far=value)
        with pytest.raises(CalibrationError):
            min_dcf(*args, p_target=value)
    for options in (
        {"p_target": 0},
        {"p_target": 5e-324},
        {"p_target": Fraction(2**55 - 1, 2**55)},
        {"p_target": 1e-200, "c_miss": 1e-150},
        {"p_target": 0.99, "c_fa": 5e-324},
        {"c_miss": -1},
        {"c_fa": np.nan},
        {"c_miss": False},
    ):
        with pytest.raises(CalibrationError):
            min_dcf(*args, **options)
    with pytest.raises(CalibrationError):
        min_dcf([2**53, 0], [1, 0])


@pytest.mark.parametrize("tiny", [Fraction(1, 10**400), Fraction(-1, 10**400)])
def test_nonzero_values_cannot_disappear_when_cast_to_double(tiny):
    for metric in (compute_calibration, min_dcf):
        with pytest.raises(CalibrationError):
            metric([tiny, 0], [True, False])
    for option in ("c_miss", "c_fa"):
        with pytest.raises(CalibrationError):
            min_dcf([0.1, 0.9], [True, False], **{option: tiny})


@pytest.mark.parametrize(
    "header",
    [
        "",
        "left,right,same\n",
        "A,B,LABEL\n",
        "file1,file2,label\n",
        "file_a,file_b,same\n",
    ],
)
def test_csv_quoted_names_headers_and_comments(tmp_path, header):
    path = _write(
        tmp_path,
        "t.CSV",
        "  # generated\n\n" + header + '"#路径, A.wav","answer, ""B"".wav",TRUE\n'
        "\"line\n#not a comment\",reply.wav,'no'\n",
    )
    assert load_trial_list(path, dataset_root=tmp_path) == [
        SpeakerTrial(tmp_path / "#路径, A.wav", tmp_path / 'answer, "B".wav', True),
        SpeakerTrial(tmp_path / "line\n#not a comment", tmp_path / "reply.wav", False),
    ]


def test_csv_preserves_path_whitespace_and_different_speakers(tmp_path):
    p = _write(
        tmp_path,
        "spaces.csv",
        'left,right,same\na.wav,a.wav,1\n" a.wav",a.wav,0\n'
        '" a.wav"," a.wav", YES \n"\na.wav\n","a.wav ",0\n',
    )
    assert load_trial_list(p) == [
        SpeakerTrial(Path("a.wav"), Path("a.wav"), True),
        SpeakerTrial(Path(" a.wav"), Path("a.wav"), False),
        SpeakerTrial(Path(" a.wav"), Path(" a.wav"), True),
        SpeakerTrial(Path("\na.wav\n"), Path("a.wav "), False),
    ]


@pytest.mark.parametrize("first", ["left", "a", "file1", "file_a"])
def test_first_filename_is_not_a_header(tmp_path, first):
    p = _write(tmp_path, "t.csv", f"{first},b.wav,1\na.wav,c.wav,0\n")
    assert load_trial_list(p) == [
        SpeakerTrial(Path(first), Path("b.wav"), True),
        SpeakerTrial(Path("a.wav"), Path("c.wav"), False),
    ]


def test_voxceleb_formats_json_and_limit(tmp_path):
    p = _write(tmp_path, "t.txt", "  # trial\n1 a b\nc d non-target\nmalformed\n")
    assert load_trial_list(p, limit=np.int32(2)) == [
        SpeakerTrial(Path("a"), Path("b"), True),
        SpeakerTrial(Path("c"), Path("d"), False),
    ]
    with pytest.raises(ValueError, match="第 4 行"):
        load_trial_list(p)
    for limit in (0, -1, True, np.bool_(True), 1.0, np.nan):
        with pytest.raises(ValueError, match="limit"):
            load_trial_list(p, limit=limit)
    q = _write(
        tmp_path,
        "t.jsonl",
        '{"left":"a","right":"b","same":true}\n'
        '{"left":"c","right":"d","same":"False"}\n',
    )
    assert load_trial_list(q) == load_trial_list(p, limit=2)


@pytest.mark.parametrize(
    "suffix,bad",
    [
        ("txt", "a b"),
        ("txt", "a.wav/. b 1"),
        ("csv", "a,b.wav/,0"),
        ("txt", "a b 1 extra"),
        ("txt", "a b probably"),
        ("txt", "0 b 1"),
        ("csv", 'a,"b,1'),
        ("csv", "a,b"),
        ("csv", "a,b,1,x"),
        ("csv", "a,b,"),
        ("csv", "a, ,0"),
        ("csv", "a,b,unknown"),
        ("jsonl", '{"left":"a","right":"b","same":false,"same":true}'),
        ("jsonl", '{"left":"a","right":"b","same":"yes?"}'),
        ("jsonl", '{"left":"a","right":"b","same":null}'),
        ("jsonl", '{"left":"a","right":"b","same":1.0000000000000000001}'),
        ("jsonl", '{"left":42,"right":"b","same":0}'),
        ("jsonl", '{"left":"a","right":"b"}'),
        ("jsonl", '{"left":"a","right":"b","same":1e-999}'),
        ("jsonl", '{"left":"a","right":"b","same":1e999999999999999999999}'),
        ("jsonl", "[]"),
        ("jsonl", "{"),
    ],
)
def test_malformed_trial_has_location_and_no_partial_result(tmp_path, suffix, bad):
    p = _write(tmp_path, f"t.{suffix}", f"# comments\n\n{bad}\n")
    with pytest.raises(ValueError, match="第 3 行"):
        load_trial_list(p)


@pytest.mark.parametrize("existing", [False, True])
def test_cli_rejects_bad_trial_before_model_or_report(tmp_path, monkeypatch, existing):
    trials = _write(tmp_path, "t.txt", "1 a b\n0 a c\na c unknown\n")
    output = tmp_path / "report.json"
    before = b'{"value":1}'
    if existing:
        output.write_bytes(before)
    engine = Mock(side_effect=AssertionError("unexpected model"))
    monkeypatch.setattr(cli, "VoiceprintEngine", engine)
    args = cli.build_parser().parse_args(
        ["evaluate", "speaker", str(trials), "--offline", "--out", str(output)]
    )
    with pytest.raises(ValueError, match="输出路径已存在" if existing else "第 3 行"):
        cli._cmd_evaluate_speaker(args)
    engine.assert_not_called()
    if existing:
        assert output.read_bytes() == before
    else:
        assert not output.exists()
