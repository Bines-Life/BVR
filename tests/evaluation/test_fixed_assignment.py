"""用宿主或波形给出的配对评分，不能按文字悄悄调换人。"""

import json
import os
from pathlib import Path
from types import MappingProxyType
from unittest.mock import Mock

import pytest

from bvr.cli import main
from bvr.evaluation import transcript, transcript_metrics


@pytest.mark.parametrize("unit", ["char", "word", "mixed"])
def test_fixed_track_ids_detect_a_whole_speaker_swap(unit):
    refs = {"A": "早", "B": "晚"}
    hyps = {"1": "晚", "2": "早"}
    auto = transcript_metrics(refs, hyps, unit=unit)
    assert auto.errors == 0 and auto.assignment_mode == "optimal"
    assert "assignment_mode" not in auto.to_dict()
    assert auto == transcript_metrics(refs, hyps, unit=unit, assignment=None)
    score = transcript_metrics(
        refs, hyps, unit=unit, assignment=MappingProxyType({"B": "2", "A": "1"})
    )
    assert score.errors == score.substitutions == score.reference_units == 2
    assert score.error_rate == 1.0
    assert score.assignment_mode == score.to_dict()["assignment_mode"] == "fixed"
    assert score.to_dict()["schema_version"] == "bvr.asr-metrics.v1"
    assert "早" not in str(score.to_dict())
    assert [(m.reference_id, m.track_id) for m in score.matches] == [
        ("A", "1"),
        ("B", "2"),
    ]


def test_unassigned_tracks_are_not_matched_by_text_or_by_id():
    refs = {"a": "one two", "b": "同", "quiet": ""}
    hyps = {"x": "one", "b": "同", "z": "", "q": "extra"}
    score = transcript_metrics(refs, hyps, assignment={"quiet": "z", "a": "x"})
    assert (score.reference_units, score.hypothesis_units) == (3, 3)
    assert (score.substitutions, score.deletions, score.insertions) == (0, 2, 2)
    assert score.error_rate == pytest.approx(4 / 3)
    assert [(m.reference_id, m.track_id) for m in score.matches] == [
        ("a", "x"),
        ("b", None),
        ("quiet", "z"),
        (None, "b"),
        (None, "q"),
    ]
    empty = transcript_metrics(refs, hyps, assignment={})
    assert empty.deletions == empty.insertions == 3
    assert len(empty.matches) == 7
    assert empty.error_rate == 2


@pytest.mark.parametrize(
    "refs,hyps,sdi",
    [
        ({}, {}, (0, 0, 0)),
        ({}, {"x": "one two"}, (0, 0, 2)),
        ({"r": ""}, {"x": "甲乙"}, (0, 0, 2)),
        ({"r": "甲乙"}, {}, (0, 2, 0)),
        ({"r": "one"}, {"x": ""}, (0, 1, 0)),
    ],
)
def test_no_usable_speech(refs, hyps, sdi):
    score = transcript_metrics(
        refs, hyps, assignment={"r": "x"} if refs and hyps else {}
    )
    assert (score.substitutions, score.deletions, score.insertions) == sdi
    assert score.error_rate == (1.0 if score.reference_units else None)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [("a", "x")],
        0,
        False,
        "",
        {"a": " "},
        {"a": None},
        {"a": False},
        {None: "x"},
        {1: "x"},
        {"a": 1},
        {"a": "X"},
        {"a": " x"},
        {"A": "x"},
        {"a": "x", "b": "x"},
        {"x": "a"},
    ],
)
def test_validate_all_ids_before_scoring(bad, monkeypatch):
    edit = Mock(side_effect=AssertionError("尚未验证映射"))
    monkeypatch.setattr(transcript, "_edit_counts", edit)
    with pytest.raises(ValueError):
        transcript_metrics(
            {"a": "foo", "b": "bar"}, {"x": "foo", "y": "bar"}, assignment=bad
        )
    edit.assert_not_called()


def test_explicit_assignment_only_scores_provided_pairs(monkeypatch):
    monkeypatch.setattr(
        transcript, "linear_sum_assignment", Mock(side_effect=AssertionError)
    )
    edits = Mock(wraps=transcript._edit_counts)
    monkeypatch.setattr(transcript, "_edit_counts", edits)
    refs = {str(i): "never expose this" for i in range(800)}
    hyps = {str(i): "other" for i in range(950)}
    score = transcript_metrics(refs, hyps, assignment={"123": "321", "40": "8"})
    assert edits.call_count == 2
    assert (
        score.substitutions == 2 and score.deletions == 2398 and score.insertions == 948
    )
    assert "never expose" not in str(score.to_dict())


@pytest.fixture
def cli_files(tmp_path):
    ref = tmp_path / "refs.json"
    ref.write_text('{"a":"早","b":"晚"}', encoding="utf-8")
    hyp = tmp_path / "timeline.asr.json"
    hyp.write_text(
        json.dumps(
            {
                "schema_version": "bvr.timeline.v1",
                "tracks": [
                    {
                        "kind": "speech",
                        "track_id": key,
                        "speaker_id": name,
                        "utterances": [{"text": text, "start_ms": 0}],
                    }
                    for key, name, text in [("one", "a", "晚"), ("two", "b", "早")]
                ],
            }
        ),
        encoding="utf-8",
    )
    assignment = tmp_path / "pairs.json"
    assignment.write_text('{"b":"two","a":"one"}', encoding="utf-8-sig")
    out = tmp_path / "report.json"
    args = ["evaluate", "asr", "--reference", str(ref), "--hypothesis", str(tmp_path)]
    return args, assignment, out


def test_cli_switches_assignment_without_rewriting_input(cli_files, capsys):
    args, path, out = cli_files
    fixed = args + ["--assignment", str(path)]
    assert main(fixed) == 0
    assert "assignment=fixed" in capsys.readouterr().out
    for cmd, expected in [(args, 0), (fixed, 2), (fixed, 2), (args, 0)]:
        assert main([*cmd, "--out", str(out), "--json"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert json.loads(out.read_text(encoding="utf-8")) == data
        assert data["errors"] == expected
        assert data.get("assignment_mode") == ("fixed" if expected else None)
    path.write_text("{}", encoding="utf-8")
    assert main([*fixed, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["errors"] == 4
    assert main([*fixed, "--out", str(path)]) == 1
    assert path.read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize(
    "contents",
    [
        "null",
        "[" * 5000 + "]" * 5000,
        "false",
        "[]",
        '{"a":"one","a":"two"}',
        '{"a":"one","b":"one"}',
        '{"a":null}',
        '{"a":"a"}',
        '{"c":"two"}',
    ],
)
def test_invalid_assignment_never_publishes_or_falls_back(cli_files, contents):
    args, path, out = cli_files
    assert main([*args, "--out", str(out)]) == 0
    previous = out.read_bytes()
    path.write_text(contents, encoding="utf-8")
    assert main([*args, "--assignment", str(path), "--out", str(out)]) == 1
    assert out.read_bytes() == previous


def test_fixed_report_cannot_overwrite_junk_with_a_mode_field(cli_files):
    args, path, out = cli_files
    assert main([*args, "--out", str(out)]) == 0
    old = json.loads(out.read_text(encoding="utf-8"))
    old["assignment_mode"] = "unrelated"
    out.write_text(json.dumps(old), encoding="utf-8")
    assert main([*args, "--assignment", str(path), "--out", str(out)]) == 1
    assert json.loads(out.read_text(encoding="utf-8")) == old


@pytest.mark.parametrize("flag", ["--assignment", "--hypothesis", "--reference"])
def test_file_inputs_cannot_silently_drop_path_components(cli_files, flag):
    args, path, out = cli_files
    assert main([*args, "--out", str(out)]) == 0
    previous = out.read_bytes()
    command = [*args, "--assignment", str(path), "--out", str(out)]
    index = command.index(flag) + 1
    if flag == "--hypothesis":
        command[index] = str(path.parent / "timeline.asr.json")
    original = command[index]
    for bad in (original + "/", original + "/.", original + "/..", ""):
        command[index] = bad
        assert main(command) == 1
        assert out.read_bytes() == previous


def test_unexpandable_home_is_invalid(cli_files, monkeypatch):
    args, path, out = cli_files
    expanduser = Path.expanduser

    def expand(value):
        if value == path:
            raise RuntimeError("no such user")
        return expanduser(value)

    monkeypatch.setattr(Path, "expanduser", expand)
    assert main([*args, "--assignment", str(path), "--out", str(out)]) == 1
    assert not out.exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires FIFO")
def test_reject_fifo_before_opening(cli_files, monkeypatch):
    args, path, out = cli_files
    path.unlink()
    os.mkfifo(path)
    original = Path.open

    def check_open(file, *a, **kw):
        if file.samefile(path):
            pytest.fail("attempted to open a FIFO")
        return original(file, *a, **kw)

    monkeypatch.setattr(Path, "open", check_open)
    assert main([*args, "--assignment", str(path), "--out", str(out)]) == 1
    assert not out.exists()


def test_assignment_preserves_alias_parent_and_project_directory(cli_files):
    args, path, out = cli_files
    child = path.parent / "child"
    child.mkdir()
    alias = path.parent / "elsewhere" / "alias"
    alias.parent.mkdir()
    try:
        alias.symlink_to(child, target_is_directory=True)
    except OSError:
        pytest.skip("no symlink permission")
    args[-1] += "/."
    request = alias / ".." / path.name
    assert main([*args, "--assignment", str(request), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["errors"] == 2


def test_sdk_requires_serializable_strings():
    fake = Mock(spec=str)
    with pytest.raises(ValueError):
        transcript_metrics({fake: "a"}, {"b": "a"}, assignment={fake: "b"})
    with pytest.raises(ValueError):
        transcript_metrics({"a": fake}, {"b": "a"}, assignment={"a": "b"})

    with pytest.raises(ValueError):
        transcript_metrics({"\ud800": "a"}, {"b": "a"}, assignment={})

    class Label(str):
        pass

    result = transcript_metrics(
        {Label("a"): "a"}, {"b": "a"}, assignment={"a": Label("b")}
    )
    assert json.loads(json.dumps(result.to_dict()))["errors"] == 0


def test_sdk_pairs_match_only_real_id_contents():
    class Alias(str):
        def __hash__(self):
            return hash("one")

        def __eq__(self, other):
            return other == "one"

        def __str__(self):
            return "one"

    class SameLabel(str):
        __hash__ = None

    class Distinct(str):
        __hash__ = object.__hash__
        __eq__ = object.__eq__

    refs = {"a": "one"}
    hyps = {"one": "one"}
    with pytest.raises(ValueError):
        transcript_metrics(refs, hyps, assignment={"a": Alias("two")})
    assert (
        transcript_metrics(refs, hyps, assignment={"a": SameLabel("one")}).errors == 0
    )
    duplicate = {Distinct("same"): "one", Distinct("same"): "two"}
    assert len(duplicate) == 2
    with pytest.raises(ValueError, match="重复"):
        transcript_metrics(duplicate, hyps, assignment={"same": "one"})
