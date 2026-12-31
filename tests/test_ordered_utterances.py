"""将已有转写排回同一时间轴，不改变句子、身份或原始工程。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from bvr import BvrError, BVRPipeline, DecompositionConfig
from bvr.asr import TimedToken, Transcriber, Utterance, ordered_utterances
from bvr.models import file_sha256


def _line(track="z", start=100, end=400):
    tokens = (TimedToken("好", start), TimedToken(" ", end), TimedToken("！", end))
    return Utterance(track, "张三", start, end, "好！", "zh", tokens)


def _project(*tracks, **fields):
    return {"schema_version": "bvr.timeline.v1", "tracks": list(tracks), **fields}


def _track(**fields):
    return {"kind": "speech", "track_id": "z", "utterances": [], **fields}


def test_overlap_ties_and_repetition_preserve_source_order_and_identity():
    early = _line("b", 20, 500)
    first, second, third = _line(), _line(end=320), _line("a", end=250)
    data = _project(
        _track(utterances=[item.to_dict() for item in (first, second, second)]),
        {"kind": "music", "track_id": "m", "utterances": ["not speech"]},
        _track(track_id="a", utterances=[third.to_dict()]),
        _track(track_id="b", utterances=[early.to_dict()]),
        duration_ms=500,
    )
    before = deepcopy(data)
    result = ordered_utterances(data)
    assert data == before
    assert result == (early, first, second, second, third)
    assert ordered_utterances(result) == result
    data["tracks"][0]["utterances"][0]["tokens"].clear()
    assert result[1].tokens == first.tokens


def test_missing_parent_fields_explicit_unknown_and_anonymous_track():
    # 手写字幕可只传起止和文本，无需音频路径。
    row = {"start_ms": 0, "end_ms": 1, "text": " 🐈 "}
    data = _project(
        _track(speaker_id="A", utterances=[row, dict(row, speaker_id=None)]),
        _track(track_id="t", utterances=[dict(row, speaker_id="B")]),
    )
    lines = ordered_utterances(data)
    assert [(item.track_id, item.speaker_id) for item in lines] == [
        ("z", "A"),
        ("z", None),
        ("t", "B"),
    ]
    assert all(
        item.text == " 🐈 " and item.language is None and item.tokens == ()
        for item in lines
    )


def test_strip_mutable_subclasses_without_coercing_text():
    class Tagged(str):
        __hash__ = None

        def __str__(self):
            return "different text"

    text = Tagged("你好 👋")
    text.labels = []
    token = TimedToken(text, 100)
    line = Utterance(Tagged("z"), Tagged("A"), 100, 200, text, Tagged("zh"), (token,))
    doc = _project(_track(track_id=Tagged("z"), utterances=[vars(line)]))
    rows = ordered_utterances(doc)
    assert ordered_utterances([line]) == rows
    text.labels.append("changed")
    (row,) = rows
    assert row.text == row.tokens[0].text == "你好 👋"
    for value in (
        row.track_id,
        row.speaker_id,
        row.text,
        row.language,
        row.tokens[0].text,
    ):
        assert type(value) is str


def test_serialized_results_always_have_utf8_text():
    bad = json.loads(r'"\udc00"')
    row = _line().to_dict()
    for key in ("track_id", "speaker_id", "text", "language"):
        with pytest.raises(BvrError):
            ordered_utterances({"utterances": [{**row, key: bad}]})
    row["tokens"][1]["text"] = bad
    with pytest.raises(BvrError):
        ordered_utterances({"utterances": [row]})
    with pytest.raises(BvrError):
        ordered_utterances(_project(_track(), schema_version=np.array([1, 2])))


def test_merged_streams_keep_absolute_clock_and_copy_tokens():
    start = 2**64
    first = _line("first", start, start + 2500)
    second = _line("second", start + 10, start + 2010)
    tokens = list(first.tokens)
    rows = [second, replace(first, tokens=tokens)]
    result = ordered_utterances(rows)
    tokens.clear()
    assert result == (first, second)
    assert rows[0] is second
    assert (
        ordered_utterances({"utterances": [second.to_dict(), first.to_dict()]})
        == result
    )
    np_row = _line(start=np.int64(42), end=np.uint64(92))
    (item,) = ordered_utterances([np_row])
    assert item == np_row
    assert (
        type(item.start_ms) is type(item.end_ms) is type(item.tokens[-1].time_ms) is int
    )


@pytest.mark.parametrize(
    "data",
    [
        (),
        [],
        {"utterances": []},
        _project(_track()),
        _project(metadata={"asr": {"model": "test"}}),
        _project({"kind": "background"}, metadata={"asr": {"model": "test"}}),
    ],
)
def test_empty_transcripts(data):
    assert ordered_utterances(data) == ()


@pytest.mark.parametrize(
    "data",
    [
        None,
        "",
        b"",
        memoryview(b""),
        {},
        [_line().to_dict()],
        [None],
        {"utterances": None},
        {"utterances": [1]},
        {"utterances": [{}]},
        {"utterances": [], "tracks": []},
        {"utterances": [], "schema_version": "bvr.timeline.v1"},
        _project(),
        _project(metadata={"asr": {}}),
        _project({"kind": "music", "utterances": []}),
        _project(_track(), schema_version="other"),
        _project(_track(), utterances=[]),
        _project(None),
        _project({"kind": "speech", "track_id": "z"}),
        _project(_track(), {"kind": "speech", "track_id": "t"}),
        _project(_track(track_id=" ")),
        _project(_track(), _track()),
        _project(_track(), {"kind": "music", "track_id": "z"}),
        _project(_track(track_id="a", utterances=[_line().to_dict()])),
        _project(_track(speaker_id="B", utterances=[_line().to_dict()])),
        _project(_track(utterances=[dict(_line().to_dict(), track_id=None)])),
        _project(_track(utterances=[_line().to_dict()]), duration_ms=399),
        _project(
            _track(duration_ms=399, utterances=[_line().to_dict()]), duration_ms=500
        ),
        _project(_track(duration_ms=501), duration_ms=500),
        _project(_track(duration_ms=False)),
    ],
)
def test_reject_ambiguous_malformed_or_untranscribed_inputs(data):
    with pytest.raises(BvrError):
        ordered_utterances(data)


@pytest.mark.parametrize(
    "change",
    [
        {"start_ms": -1},
        {"start_ms": True},
        {"start_ms": np.bool_(True)},
        {"start_ms": Mock(spec=int)},
        {"start_ms": 100.0},
        {"end_ms": float("inf")},
        {"end_ms": 100},
        {"end_ms": 99},
        {"text": "  "},
        {"track_id": None},
        {"speaker_id": 42},
        {"language": False},
        {"tokens": "好"},
        {"tokens": [None]},
        {"tokens": [{}]},
        {"tokens": [TimedToken(11, 200)]},
        {"tokens": [TimedToken("早", 99)]},
        {"tokens": [TimedToken("晚", 401)]},
        {"tokens": [TimedToken("错", 300), TimedToken("序", 250)]},
        {"tokens": [TimedToken("错", True)]},
    ],
)
def test_json_and_sdk_reject_invalid_rows(change):
    line = replace(_line(), **change)
    with pytest.raises(BvrError):
        ordered_utterances((line,))
    with pytest.raises(BvrError):
        ordered_utterances({"utterances": [line.to_dict()]})


@pytest.mark.integration
def test_real_cli_stream_and_project_on_one_recording(tmp_path):
    if os.getenv("BVR_RUN_INTEGRATION") != "1" or not os.getenv("BVR_ASR_TEST_WAV"):
        pytest.skip(
            "requires local decomposition and ASR models and the pinned ASR WAV"
        )
    wav = Path(os.environ["BVR_ASR_TEST_WAV"]).resolve()
    assert (
        file_sha256(wav)
        == "b77f1794fe374a0ba1ee1dc458bfaf9349496cbbfc32780c50ba3c5a7ad8e373"
    )
    transcriber = Transcriber(auto_download=False)
    command = [
        sys.executable,
        "-m",
        "bvr",
        "transcribe",
        str(wav),
        "--offline",
        "--json",
    ]
    cli = subprocess.run(command, check=True, capture_output=True, timeout=90)
    single = transcriber.transcribe(wav)
    assert single and ordered_utterances(json.loads(cli.stdout)) == single

    pcm, rate = sf.read(wav, dtype="int16")
    assert rate == 16000
    final = []
    for track, offset in (("late", 700), ("early", 30)):
        stream = transcriber.open_stream(track_id=track, offset_ms=offset)
        final.extend(stream.accept(pcm))
        final.extend(stream.flush())
    merged = ordered_utterances(final)
    assert [row.track_id for row in merged] == ["early", "late"]
    assert merged[1].start_ms - merged[0].start_ms == 670

    pipeline = BVRPipeline(
        DecompositionConfig(auto_download=False, single="speech", num_threads=2)
    )
    project = tmp_path / "会议.bvr"
    doc = pipeline.process(wav, project)
    rows = ordered_utterances(doc)
    assert rows and all(row.tokens for row in rows)
    saved = json.loads((project / "timeline.asr.json").read_text("utf-8"))
    assert (
        ordered_utterances(saved)
        == ordered_utterances(transcriber.transcribe_project(project, write=False))
        == rows
    )
    quiet = pipeline.process(
        (np.zeros(rate, dtype=np.int16), rate), tmp_path / "quiet.bvr"
    )
    assert ordered_utterances(quiet) == ()
