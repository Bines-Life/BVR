"""逐轨转写评测的距离、匹配和 JSON 接入。"""

from __future__ import annotations

import itertools
import json

import pytest

from bvr.cli import main
from bvr.errors import BvrError
from bvr.evaluation import transcript_metrics, transcript_tracks
from bvr.evaluation.transcript import _edit_counts


def _oracle(a, b):
    # 用普通二维动态规划独立校验向量化实现与平局规则。
    table = [[(i + j, 0) for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            d, s = table[i - 1][j - 1]
            left, above = table[i][j - 1], table[i - 1][j]
            table[i][j] = min(
                (d + (x != y), s + (x != y)),
                (left[0] + 1, left[1]),
                (above[0] + 1, above[1]),
            )
    return table[-1][-1]


def test_edits_match_exhaustive_short_reference():
    sequences = [list(p) for n in range(5) for p in itertools.product("ab", repeat=n)]
    for a, b in itertools.product(sequences, repeat=2):
        s, d, i = _edit_counts(a, b)
        assert (s + d + i, s) == _oracle(a, b)
        assert len(a) + i - d == len(b) and min(s, d, i) >= 0


def test_long_transcript():
    metrics = transcript_metrics({"a": "甲" * 4096}, {"b": "乙" * 4096})
    assert metrics.substitutions == metrics.errors == 4096
    assert metrics.error_rate == 1


def test_optimal_permutation_handles_reordered_tracks_and_extra_speech():
    metrics = transcript_metrics(
        {"alice": "测试，ＢＶＲ ３２", "bob": "Don’t stop!"},
        {"one": "DON'T stop", "two": "测试 bvr 32", "three": "是是是"},
    )
    assert metrics.reference_units == 6
    assert metrics.hypothesis_units == 9
    assert metrics.insertions == metrics.errors == 3
    assert metrics.error_rate == 0.5
    assert [(row.reference_id, row.track_id) for row in metrics.matches] == [
        ("alice", "two"),
        ("bob", "one"),
        (None, "three"),
    ]
    assert "DON'T" not in str(metrics.to_dict())


def test_split_speaker_cannot_reassign_per_utterance():
    refs = {"alice": "one two three", "bob": "four five six"}
    hyps = {"x": "one two six", "y": "four five three"}
    result = transcript_metrics(refs, hyps, unit="word")
    assert result.errors == result.substitutions == 2
    assert result.error_rate == 2 / 6


def test_missing_track_and_micro_average():
    metrics = transcript_metrics({"a": "甲乙丙丁", "b": "二"}, {"x": "甲乙丙"})
    assert metrics.errors == metrics.deletions == 2
    assert metrics.error_rate == 2 / 5
    assert metrics.matches[1].track_id is None


def test_empty_and_zero_denominator_are_distinct():
    assert transcript_metrics({}, {}).matches == ()
    silence = transcript_metrics({"a": "！？"}, {"h": "你好"})
    assert silence.insertions == 2 and silence.error_rate is None
    assert transcript_metrics({"a": "hello"}, {}).error_rate == 1
    assert transcript_metrics({"a": "a"}, {"x": "a b c d"}).error_rate == 3
    assert (
        transcript_metrics({"a": "abc"}, {"x": "Ab"}, unit="char").error_rate == 1 / 3
    )


def test_timestamp_sort_and_empty_track():
    unsorted = [
        {"track_id": "x", "text": "B", "start_ms": 10},
        {"track_id": "x", "text": "A", "start_ms": 0},
        {"track_id": "x", "text": "C", "start_ms": 10},
    ]
    assert transcript_tracks({"utterances": unsorted}) == {"x": "A B C"}
    assert transcript_tracks({"utterances": []}) == {}
    project = {
        "schema_version": "bvr.timeline.v1",
        "tracks": [
            {
                "kind": "speech",
                "speaker_id": None,
                "track_id": "x",
                "utterances": unsorted,
            },
            {"kind": "speech", "speaker_id": None, "track_id": "y", "utterances": []},
            {"kind": "music", "utterances": unsorted},
        ],
    }
    assert transcript_tracks(project) == {"x": "A B C", "y": ""}


@pytest.mark.parametrize("value", [[], {"a": 2}, {"": "hi"}, {None: "ok"}])
def test_reject_invalid_reference(value):
    with pytest.raises(ValueError):
        transcript_metrics(value, {})


@pytest.mark.parametrize(
    "rows",
    [
        None,
        [0],
        [{"text": "x", "start_ms": True}],
        [{"text": "x", "start_ms": -1}],
        [{"text": "bad", "start_ms": 0, "track_id": "other"}],
        [{"text": {}, "start_ms": 1}],
    ],
)
def test_reject_invalid_utterances(rows):
    track = {"kind": "speech", "track_id": "x", "utterances": rows}
    with pytest.raises(BvrError):
        transcript_tracks({"schema_version": "bvr.timeline.v1", "tracks": [track]})


def test_reject_duplicate_track_and_untranscribed_speech():
    track = {"kind": "speech", "track_id": "x", "utterances": []}
    with pytest.raises(BvrError, match="重复"):
        transcript_tracks(
            {"schema_version": "bvr.timeline.v1", "tracks": [track, track]}
        )
    with pytest.raises(BvrError, match="utterances"):
        transcript_tracks(
            {
                "schema_version": "bvr.timeline.v1",
                "tracks": [{"kind": "speech", "track_id": "x"}],
            }
        )


def test_cli_works_without_models_and_rejects_input_overwrite(tmp_path, capsys):
    ref = tmp_path / "ref.json"
    ref.write_text('{"alice": "你 好"}', encoding="utf-8-sig")
    hyp = tmp_path / "timeline.asr.json"
    hyp.write_text(
        json.dumps(
            {
                "schema_version": "bvr.timeline.v1",
                "tracks": [
                    {
                        "track_id": "1",
                        "kind": "speech",
                        "utterances": [{"text": "你", "start_ms": 50}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "report" / "metrics.json"
    args = ["evaluate", "asr", "--reference", str(ref), "--hypothesis", str(tmp_path)]
    assert main(args + ["--out", str(out), "--json", "--unit", "char"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert json.loads(out.read_text(encoding="utf-8")) == payload
    assert payload["error_rate"] == 0.5
    assert payload["matches"][0]["deletions"] == 1
    assert main(args + ["--out", str(hyp)]) == 1
    assert "覆盖" in capsys.readouterr().err
    ref.write_text('{"x":"a","x":"b"}', encoding="utf-8")
    assert main(args) == 1
    assert "重复" in capsys.readouterr().err


@pytest.mark.parametrize(
    "refs,hyps",
    [
        (["a", "ab"], ["ab", "cde", "bc"]),
        (["a", "abc", "cccccc"], ["a", "c"]),
        (["abcd"], ["xyz", "abc", "abcdefghijk"]),
        (["aa", "aa", "ca"], ["ab", "ab", "aab"]),
    ],
)
def test_rectangular_assignment_matches_brute_force(refs, hyps):
    result = transcript_metrics(
        {str(i): t for i, t in enumerate(refs)},
        {str(i): t for i, t in enumerate(hyps)},
        unit="char",
    )
    size = max(len(refs), len(hyps))
    padded = refs + [""] * (size - len(refs))
    expected = min(
        sum(_oracle(a, b)[0] for a, b in zip(padded, permutation, strict=True))
        for permutation in itertools.permutations(hyps + [""] * (size - len(hyps)))
    )
    assert result.errors == expected


def test_assignment_tie_breaks_on_total_substitutions():
    for hyps in ({"h1": "b", "h2": "aa"}, {"h2": "aa", "h1": "b"}):
        report = transcript_metrics({"r1": "bb", "r2": ""}, hyps, unit="char")
        assert (report.substitutions, report.deletions, report.insertions) == (0, 1, 2)


@pytest.mark.parametrize("end", [False, -5, 0, 1.5])
def test_reject_invalid_end_time(end):
    with pytest.raises(BvrError, match="end_ms"):
        transcript_tracks(
            {
                "utterances": [
                    {"start_ms": 0, "end_ms": end, "track_id": "a", "text": ""}
                ]
            }
        )


def test_reject_malformed_timeline():
    with pytest.raises(BvrError):
        transcript_tracks({"schema_version": "bvr.timeline.v1", "utterances": []})


def test_asr_report_protects_input_aliases_and_project(tmp_path):
    ref = tmp_path / "ref.json"
    ref.write_text('{"a":"hello"}', encoding="utf-8")
    hyp = tmp_path / "timeline.asr.json"
    hyp.write_text('{"schema_version":"bvr.timeline.v1","tracks":[]}', encoding="utf-8")
    args = ["evaluate", "asr", "--reference", str(ref), "--hypothesis", str(tmp_path)]
    original = tmp_path / "timeline.json"
    original.write_bytes(b"preserve me")
    audio = tmp_path / "tracks" / "stem.wav"
    audio.parent.mkdir()
    audio.write_bytes(b"audio")
    for target in [tmp_path / "missing" / ".." / ref.name, original, audio]:
        assert main([*args, "--out", str(target)]) == 1
    assert ref.read_text(encoding="utf-8") == '{"a":"hello"}'
    assert original.read_bytes() == b"preserve me" and audio.read_bytes() == b"audio"
    out = tmp_path / "report.json"
    for _ in range(2):
        assert main([*args, "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["errors"] == 1


def test_report_protects_symlinked_project_and_tracks(tmp_path):
    root = tmp_path / "project"
    (root / "tracks").mkdir(parents=True)
    ref = tmp_path / "ref.json"
    ref.write_text('{"a":"hi"}', encoding="utf-8")
    hyp = root / "timeline.asr.json"
    hyp.write_text('{"schema_version":"bvr.timeline.v1","tracks":[]}', encoding="utf-8")
    master = root / "timeline.json"
    master.write_text('{"tracks": []}', encoding="utf-8")
    alias = tmp_path / "soft"
    link = root / "tracks" / "a.wav"
    try:
        alias.symlink_to(hyp)
        link.symlink_to(tmp_path / "missing")
    except OSError:
        pytest.skip("no symlink permission")
    args = ["evaluate", "asr", "--reference", str(ref), "--hypothesis", str(alias)]
    for target in (master, link):
        assert main([*args, "--out", str(target)]) == 1
    assert link.is_symlink() and master.read_text(encoding="utf-8") == '{"tracks": []}'


@pytest.mark.parametrize("existing", [False, True])
def test_report_preserves_files_changed_during_staging(tmp_path, monkeypatch, existing):
    from bvr.cli import evaluate

    ref = tmp_path / "ref.json"
    ref.write_text('{"a":"hi"}', encoding="utf-8")
    hyp = tmp_path / "hyp.json"
    hyp.write_text('{"utterances":[]}', encoding="utf-8")
    out = tmp_path / "metrics.json"
    args = [
        "evaluate",
        "asr",
        "--reference",
        str(ref),
        "--hypothesis",
        str(hyp),
        "--out",
        str(out),
    ]
    if existing:
        assert main(args) == 0
    write = evaluate._write_json

    def concurrent_write(path, payload):
        write(path, payload)
        out.write_bytes(b"keep this")

    monkeypatch.setattr(evaluate, "_write_json", concurrent_write)
    assert main(args) == 1
    assert out.read_bytes() == b"keep this"
