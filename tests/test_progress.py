"""处理进度事件、分阶段跟踪和终端输出格式的回归测试喵。"""

from __future__ import annotations

import io

import pytest

from bvr.progress import (
    PROGRESS_PREFIX,
    ProgressEvent,
    ProgressStage,
    ProgressTracker,
    StderrProgress,
    decode_progress,
    encode_progress,
)


def test_progress_event_round_trip_and_invalid_lines() -> None:
    """进度事件能编码成单行再原样解回，普通日志和坏字段返回 None喵。"""
    event = ProgressEvent(
        stage="speech",
        label="正在提取语音分轨",
        fraction=0.425,
        detail="盲剥离 2/10",
        busy=False,
    )
    line = encode_progress(event)
    assert line.startswith(PROGRESS_PREFIX)
    assert "\n" not in line
    assert decode_progress(line) == event

    assert decode_progress("sherpa-onnx: output_sample_rate: 44100") is None
    assert decode_progress(PROGRESS_PREFIX + "{broken") is None
    assert decode_progress(PROGRESS_PREFIX + "[]") is None
    assert decode_progress(PROGRESS_PREFIX + '{"stage": 1, "label": "x"}') is None
    assert (
        decode_progress(
            PROGRESS_PREFIX + '{"stage": "s", "label": "x", "fraction": "half"}'
        )
        is None
    )
    assert decode_progress(
        PROGRESS_PREFIX + '{"stage": "s", "label": "x", "fraction": 2}'
    ) == ProgressEvent("s", "x", 1.0, "", False)


def test_progress_tracker_maps_weights_and_never_goes_back() -> None:
    """阶段权重折算正确，局部进度回退或忙碌事件都不会让总体百分比倒退喵。"""
    events: list[ProgressEvent] = []
    tracker = ProgressTracker(
        events.append,
        (
            ProgressStage("prepare", "准备", 0.1),
            ProgressStage("speech", "分轨", 0.9),
        ),
    )
    tracker.start("prepare", detail="加载模型")
    tracker.update("prepare", 0.5)
    tracker.finish("prepare")
    tracker.start("speech", detail="提取语音")
    tracker.update("speech", 0.5)
    tracker.update("speech", 0.2)
    tracker.update("speech", None, detail="正在用 SepFormer 分离")
    tracker.finish("speech", detail="完成")

    fractions = [event.fraction for event in events]
    assert fractions == sorted(fractions)
    assert events[0].fraction == 0.0
    assert events[0].detail == "加载模型"
    assert events[1].fraction == pytest.approx(0.05)
    assert events[2].fraction == pytest.approx(0.1)
    assert events[3].fraction == pytest.approx(0.1)
    assert events[4].fraction == pytest.approx(0.55)
    assert events[5].fraction == pytest.approx(0.55)
    busy_events = [event for event in events if event.busy]
    assert len(busy_events) == 1
    assert busy_events[0].detail == "正在用 SepFormer 分离"
    assert events[-1].fraction == 1.0
    assert events[-1].busy is False

    # 没有回调时所有调用都是空操作
    silent = ProgressTracker(None, (ProgressStage("a", "A", 1.0),))
    silent.start("a")
    silent.update("a", 0.5)
    silent.finish("a")


def test_stderr_progress_structured_and_human_modes() -> None:
    """管道模式输出可解析的进度行，终端模式单行刷新并在结束时换行喵。"""
    pipe = io.StringIO()
    structured = StderrProgress(pipe, human=False)
    event = ProgressEvent("decode", "正在转写字幕", 0.25, "第 1/4 段")
    structured(event)
    structured.close()
    lines = pipe.getvalue().splitlines()
    assert len(lines) == 1
    assert decode_progress(lines[0]) == event

    terminal = io.StringIO()
    human = StderrProgress(terminal, human=True)
    human(ProgressEvent("decode", "正在转写字幕", 0.25, "第 1/4 段"))
    human(ProgressEvent("decode", "正在转写字幕", None, "等待模型", busy=True))
    human.close()
    output = terminal.getvalue()
    assert output.startswith("\r")
    assert "正在转写字幕 · 第 1/4 段  25%" in output
    assert "正在转写字幕 · 等待模型  …" in output
    assert output.endswith("\n")


def test_fork_starts_with_completed_weight_and_independent_state():
    events = []
    tracker = ProgressTracker(
        events.append,
        (ProgressStage("prepare", "准备", 2), ProgressStage("decode", "转写", 8)),
    )
    tracker.finish("prepare")
    tracker.finish("decode")
    events.clear()
    first = tracker.fork(completed=("prepare",))
    second = tracker.fork(completed=("prepare",))
    assert events == []
    first.update("decode", None)
    first.finish("decode")
    second.start("decode")
    tracker.start("decode")
    assert [e.fraction for e in events] == [0.2, 1.0, 0.2]
    assert events[0].busy and second.active_stage == "decode"
    assert tracker.active_stage is first.active_stage is None
