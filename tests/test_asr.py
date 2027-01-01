"""ASR 服务的单元测试：PCM 输入、绝对时间戳、流式切块和离线资源检查喵。"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from bvr.asr import (
    SemanticCut,
    SemanticCutKind,
    SemanticCutPolicy,
    SpeechActivity,
    SpeechSpan,
    Transcriber,
    TranscriptionStream,
    Utterance,
)
from bvr.asr.service import _windows
from bvr.cli import main
from bvr.config import EngineConfig
from bvr.errors import BvrError, ModelChecksumError, ModelError, ModelUnavailableError
from bvr.models import ensure_asr_models
from bvr.models.manifest import SENSE_VOICE_MODEL
from bvr.progress import decode_progress
from bvr.vad import SileroSegmenter, SpeechSegment


@pytest.fixture
def backend(monkeypatch, tmp_path):
    """用确定性的假模型输出和真实音频 I/O 驱动公开接口，返回那个假的 recognizer。"""
    recognizer = Mock()
    # 固定吐出「猫」这个结果，时间戳 0.25 秒，方便断言偏移换算。
    recognizer.create_stream.return_value.result = SimpleNamespace(
        text=" 猫 ", lang="<|zh|>", tokens=["猫"], timestamps=[0.25]
    )
    vad = Mock()
    # VAD 直接返回整段都是语音，省得真跑 Silero。
    vad.segments.side_effect = lambda a: [SpeechSegment(0, len(a))]
    init_calls = []

    def fake_from_sense_voice(**kwargs):
        init_calls.append(kwargs)
        return recognizer

    monkeypatch.setattr("bvr.asr.service.ensure_asr_models", lambda *a, **kw: tmp_path)
    monkeypatch.setattr("bvr.asr.service.verify_stream_vad", lambda root: None)
    monkeypatch.setattr("bvr.asr.service.SileroSegmenter", lambda *a: vad)
    monkeypatch.setattr(
        "bvr.asr.service.sherpa_onnx.OfflineRecognizer.from_sense_voice",
        fake_from_sense_voice,
    )
    recognizer.init_calls = init_calls
    return recognizer


def test_sdk_pcm_and_absolute_token_times(backend):
    """验证 int16 PCM 输入会混成单声道单精度并叠加 offset，token 时间也带偏移。"""
    pcm = np.full((48000, 2), 8192, np.int16)
    captions = Transcriber().transcribe(
        (pcm, 48000), offset_ms=2000, track_id="mic", speaker_id="alice"
    )
    assert len(captions) == 1
    # 文本带空格也要 strip 掉；语言码 `<|zh|>` 归一化成 `zh`。
    assert captions[0].to_dict() == {
        "track_id": "mic",
        "speaker_id": "alice",
        "text": "猫",
        "language": "zh",
        "start_ms": 2000,
        "end_ms": 3000,
        "tokens": [{"text": "猫", "time_ms": 2250}],
    }
    # 48 kHz 双声道 1 秒应重采样成 16 kHz 单声道 16000 点，值约为 8192/32768 = 0.25。
    rate, audio = backend.create_stream.return_value.accept_waveform.call_args.args
    assert rate == 16000 and audio.shape == (16000,)
    assert audio[500] == pytest.approx(0.25, abs=0.001)
    # 没给任何 clip 就不该干活，返回空元组。
    assert Transcriber().transcribe((pcm, 48000), clips=[]) == ()


@pytest.mark.parametrize(
    "text", [".", "。", " … … ", "，！？", "｡､", "；：", "\u200b.\ufeff"]
)
def test_discard_only_sentence_punctuation_without_losing_activity(backend, text):
    result = backend.create_stream.return_value.result
    result.text, result.tokens = text, [text]
    engine = Transcriber()
    samples = np.full(512, 0.25, np.float32)
    assert engine.transcribe((samples, 16000)) == ()

    stream = engine.open_stream(offset_ms=123)
    vad = stream._vad
    vad.is_speech_detected.return_value = True
    vad.empty.return_value = True
    assert stream.accept(samples) == ()
    assert stream.activity.speech_detected
    vad.front = SimpleNamespace(start=0, samples=samples)
    vad.empty.side_effect = [False, True]
    assert stream.flush() == ()
    assert stream.activity.spans == (SpeechSpan(123, 155),)
    assert stream.activity.speech_ms == 32
    assert stream.flush() == ()


@pytest.mark.parametrize(
    "text",
    [
        "我！",
        "I",
        "え",
        "네",
        "唔",
        "零",
        "①",
        "9.8%",
        "+",
        "%",
        "#",
        "*",
        "@",
        "👋",
        "[笑声]",
        "Yeah.",
    ],
)
def test_keep_short_utterances_and_symbols_verbatim(backend, text):
    result = backend.create_stream.return_value.result
    result.text, result.tokens = text, [text]
    (row,) = Transcriber().transcribe((np.full(8000, 0.25), 16000), offset_ms=125)
    assert row.text == row.tokens[0].text == text
    assert (row.start_ms, row.tokens[0].time_ms, row.end_ms) == (125, 375, 625)


def test_punctuation_only_does_not_hide_invalid_model_timestamps(backend):
    result = backend.create_stream.return_value.result
    result.text, result.tokens, result.timestamps = "。", ["。"], []
    with pytest.raises(ModelError, match="时间戳"):
        Transcriber().transcribe((np.full(8000, 0.25), 16000))


def test_transcriber_use_itn_defaults_true_and_can_disable(backend):
    """SenseVoice 默认开启 ITN，调用方也可以在构造时显式关闭喵。"""
    assert Transcriber().use_itn is True
    assert backend.init_calls[-1]["use_itn"] is True

    assert Transcriber(use_itn=False).use_itn is False
    assert backend.init_calls[-1]["use_itn"] is False


def test_decode_windows_cover_long_region_without_gaps():
    """验证长区间被切成首尾相接、每段不超过 30 秒的无空隙窗口，且总覆盖到末尾。"""
    samples = np.ones(16000 * 63, np.float32)
    # 在第 27 秒处挖一个 320 点的缺口，检查窗口不会正好漏过它。
    samples[27 * 16000 : 27 * 16000 + 320] = 0
    windows = list(_windows(samples, [(16000 * 2, 16000 * 63), (0, 16000 * 2)]))
    assert windows[0][0] == 0 and windows[-1][1] == len(samples)
    assert all(0 < end - start <= 30 * 16000 for start, end in windows)
    # 相邻窗口必须首尾严丝合缝，不能重叠也不能留缝喵。
    assert all(a[1] == b[0] for a, b in pairwise(windows))
    assert 27 * 16000 <= windows[0][1] < 27 * 16000 + 320


@pytest.mark.parametrize("extra", [-1, 0, 1, 239, 240, 7839, 7840, 7999, 8000, 16000])
def test_long_region_retains_tail_and_all_samples(backend, extra):
    rate = 16000
    pcm = np.ones(30 * rate + extra, np.float32) * 0.25
    # 旧实现最喜欢切在末帧中央，30 秒 + 1 点时尾段只剩 161 点，解码时被丢弃。
    pcm[30 * rate - 320 : 30 * rate] = 0
    pcm[28 * rate : 28 * rate + 320] = 0.01
    rows = Transcriber().transcribe((pcm, rate), offset_ms=800)
    assert len(rows) == (1 if extra <= 0 else 2)
    assert rows[0].start_ms == 800
    assert rows[-1].end_ms == 800 + round(len(pcm) / 16)
    if extra > 0:
        assert rows[0].end_ms == rows[1].start_ms
        assert rows[1].end_ms - rows[1].start_ms >= 500
        # 旧切点留下足够尾段时仍然采用原来的最低能量帧。
        assert rows[0].end_ms == 800 + (28010 if extra < 7840 else 29990)
    windows = backend.create_stream.return_value.accept_waveform.call_args_list
    np.testing.assert_array_equal(np.concatenate([c.args[1] for c in windows]), pcm)


@pytest.mark.parametrize(("rate", "frames"), [(44100, 176464), (48000, 192070)])
def test_final_caption_and_token_stay_within_master_duration(
    backend, tmp_path, rate, frames
):
    """验证尾部字幕和 token 时间不会超过 master 的时长，工程重转写也一致。"""
    # 如果向上取整到下一个 16 kHz 采样点，这条时间线会被撑到 4002 ms 喵。
    duration_ms = round(frames / rate * 1000)
    audio = np.full(frames, 0.1, dtype=np.float32)
    # 故意让模型报一个超出末尾的时间戳，看看 clamp 有没有生效。
    backend.create_stream.return_value.result.timestamps = [frames / rate + 0.01]
    engine = Transcriber()
    (caption,) = engine.transcribe((audio, rate), offset_ms=750)
    assert caption.end_ms == caption.tokens[-1].time_ms == 750 + duration_ms

    sf.write(tmp_path / "speech.wav", audio, rate)
    track = {
        "kind": "speech",
        "track_id": "a",
        "file": "speech.wav",
        "clips": [{"start_ms": 0, "end_ms": duration_ms}],
    }
    manifest = {
        "schema_version": "bvr.timeline.v1",
        "duration_ms": duration_ms,
        "tracks": [track],
    }
    (tmp_path / "timeline.json").write_text(json.dumps(manifest), encoding="utf-8")
    project = engine.transcribe_project(tmp_path)
    (row,) = project["tracks"][0]["utterances"]
    # 44100/176464 和 48000/192070 都正好是 4001 ms，结束时间不能再多 1 ms。
    assert (
        row["end_ms"] == row["tokens"][-1]["time_ms"] == project["duration_ms"] == 4001
    )


def test_project_cli_preserves_tracks_overlap_and_last_good_output(
    backend, tmp_path, capsys
):
    """验证 CLI 转写保留原轨道和重叠 clip，并把结果安全写到 sidecar 不动 manifest。"""
    sf.write(tmp_path / "a.wav", np.full(32000, 0.2, np.float32), 16000)
    tracks = [
        {
            "track_id": "a",
            "file": "a.wav",
            "kind": "speech",
            "speaker_id": "alice",
            "clips": [
                {"start_ms": 500, "end_ms": 800},
                {"start_ms": 990, "end_ms": 1400},
            ],
        },
        {
            "track_id": "b",
            "file": "a.wav",
            "kind": "speech",
            "clips": [{"start_ms": 750, "end_ms": 1150}],
        },
        {"track_id": "music", "kind": "music_vocals", "file": "missing.wav"},
    ]
    # 塞两个未来字段进去，确认未知字段也会原样透传到结果里喵。
    project = {
        "schema_version": "bvr.timeline.v1",
        "tracks": tracks,
        "future_field": 123,
        "metadata": {"custom": True},
    }
    manifest = tmp_path / "timeline.json"
    manifest.write_text(json.dumps(project), encoding="utf-8")
    original = manifest.read_bytes()
    assert main(["transcribe", str(tmp_path), "--offline", "--json", "--progress"]) == 0
    output = capsys.readouterr()
    events = [decode_progress(line) for line in output.err.splitlines()]
    assert [e.detail for e in events if e.fraction == 1] == ["字幕已写入"]
    assert events[0].stage == "prepare" and events[-1].fraction == 1
    result = json.loads(output.out)
    sidecar = tmp_path / "timeline.asr.json"
    # 打印结果和落盘 sidecar 完全一致，而原 timeline.json 一个字节都没动。
    assert (
        result == json.loads(sidecar.read_text(encoding="utf-8"))
        and manifest.read_bytes() == original
    )
    assert result["future_field"] == 123 and result["metadata"]["custom"]
    a, b, music = result["tracks"]
    assert music == tracks[2] and a["clips"] == tracks[0]["clips"]
    u, v = a["utterances"][0], b["utterances"][0]
    assert len(a["utterances"]) == 1 and (u["start_ms"], u["end_ms"]) == (400, 1500)
    # a 带 speaker_id，b 没写就保持 None；重叠部分各自独立成句喵。
    assert u["speaker_id"] == "alice" and v["speaker_id"] is None
    assert v["track_id"] == "b" and (v["start_ms"], v["end_ms"]) == (650, 1250)
    good = sidecar.read_bytes()
    assert Transcriber().transcribe_project(sidecar) == result
    assert sidecar.read_bytes() == good
    # 把源文件路径改成指向工程外的 ../outside.wav，必须拒绝并保住上一次的结果。
    tracks[1]["file"] = "../outside.wav"
    manifest.write_text(json.dumps(project), encoding="utf-8")
    with pytest.raises(BvrError, match="工程目录之外"):
        Transcriber().transcribe_project(tmp_path)
    assert sidecar.read_bytes() == good


def test_offline_assets_distinguish_missing_from_corrupt(tmp_path):
    """验证离线模式下缺模型文件和文件损坏会分别报两种不同的错喵。"""
    with pytest.raises(ModelUnavailableError, match="asr-only"):
        ensure_asr_models(tmp_path, download=False)
    model = tmp_path / SENSE_VOICE_MODEL.filename
    model.parent.mkdir()
    # 放一份内容不对的假模型，校验和不过就该报 ModelChecksumError。
    model.write_bytes(b"bad")
    with pytest.raises(ModelChecksumError, match="asr-only"):
        ensure_asr_models(tmp_path, download=False)


def test_stream_chunks_keep_partial_tail_and_flush_once(backend):
    """验证流式输入会把不足一块的尾巴留到 flush，只 flush 一次且时间戳正确。"""
    transcriber = Transcriber()
    session = transcriber.open_stream(offset_ms=5000)
    vad = session._vad
    vad.empty.return_value = True
    pcm = np.full(1200, 8192, np.int16)
    # 先喂 111 点再喂剩下的，两次都没满一块，必须两边都返回空。
    assert session.accept(pcm[:111]) == ()
    assert session.accept(pcm[111:]) == ()
    assert vad.accept_waveform.call_count == 2
    for call in vad.accept_waveform.call_args_list:
        # 每次交给 VAD 的应是补零后的整块 512 点，值 0.25 来自 8192/32768。
        np.testing.assert_array_equal(call.args[0], np.full(512, 0.25))
    vad.empty.side_effect = [False, True]
    vad.front = SimpleNamespace(start=160, samples=[0.25] * (1536 - 160))
    (u,) = session.flush()
    assert (u.start_ms, u.end_ms) == (5010, 5075)
    # 第二次 flush 应返回空且不再调用 VAD 的 flush。
    assert session.flush() == () and vad.flush.call_count == 1
    with pytest.raises(ValueError, match="结束"):
        session.accept(pcm)


@pytest.mark.parametrize("dtype", [">i2", "<i2", ">f4", "<f8", np.float16])
def test_stream_wire_pcm_preserves_clock_when_a_block_is_rejected(backend, dtype):
    engine = Transcriber()
    session = engine.open_stream(offset_ms=np.uint32(4294967295))
    vad = session._vad
    vad.empty.return_value = True
    vad.is_speech_detected.return_value = True
    pcm = np.resize(np.array([-32768, -1, 0, 16384, 32767], np.int16), 1024)
    source = pcm if np.dtype(dtype).kind == "i" else pcm.astype(np.float32) / 32768
    wire = source.astype(dtype)[::-1].copy()[::-1]
    wire.setflags(write=False)
    assert not wire.flags.c_contiguous
    session.accept(wire[:575])
    activity = session.activity
    assert activity.started_ms == 4294967295
    assert type(activity.started_ms) is int
    for bad in (
        np.full(10, np.nan),
        np.full(10, -np.inf),
        np.full(10, np.finfo(np.float64).max),
        np.ones(3, np.uint16),
        np.ones(3, np.int32),
        np.ones(3, bool),
        np.ones(3, complex),
        np.ones((3, 1)),
        b"pcm",
    ):
        with np.errstate(all="raise"), pytest.raises(ValueError):
            session.accept(bad)
        assert session.activity == activity
        assert session._received == 575
        assert vad.accept_waveform.call_count == 1
    session.accept(wire[575:575])
    session.accept(wire[575:])
    session.flush()
    sent = np.concatenate([call.args[0] for call in vad.accept_waveform.call_args_list])
    expected = wire.astype(np.float32)
    if wire.dtype.kind == "i":
        expected /= 32768
    np.testing.assert_array_equal(sent, expected)
    assert session.activity.spans == (SpeechSpan(4294967295, 4294967359),)


def test_integer_offset_is_serializable_and_checked_before_loading(backend):
    engine = Transcriber()
    n = np.uint64(2**64 - 1)
    (row,) = engine.transcribe((np.ones(16000), 16000), offset_ms=n)
    assert json.loads(json.dumps(row.to_dict()))["end_ms"] == int(n) + 1000
    for value in (True, np.bool_(False), -1, np.int8(-1), 1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="offset_ms"):
            engine.transcribe("not-read.wav", offset_ms=value)
        with pytest.raises(ValueError, match="offset_ms"):
            engine.open_stream(offset_ms=value)
        with pytest.raises(ValueError, match="offset_ms"):
            TranscriptionStream(Mock(), Mock(), offset_ms=value)


@pytest.mark.parametrize("hidden", [0, np.uint64(2**64 - 1)])
def test_masked_offset_never_uses_the_underlying_clock(backend, hidden):
    engine = Transcriber()
    offset = np.ma.array(hidden, mask=True)
    with pytest.raises(ValueError, match="offset_ms"):
        engine.transcribe("not-read.wav", offset_ms=offset)
    with pytest.raises(ValueError, match="offset_ms"):
        engine.open_stream(offset_ms=offset)
    with pytest.raises(ValueError, match="offset_ms"):
        TranscriptionStream(Mock(), Mock(), offset_ms=offset)
    engine._vad.new_detector.assert_not_called()
    offset.mask = False
    (line,) = engine.transcribe((np.ones(16000), 16000), offset_ms=offset)
    assert json.loads(json.dumps(line.to_dict()))["end_ms"] == int(hidden) + 1000


def test_clock_accepts_index_without_inspecting_host_attributes(backend):
    class HostIndex:
        def __index__(self):
            return 2

        @property
        def _mask(self):
            raise AssertionError("not a NumPy masked array")

    tr = Transcriber()
    tr.open_stream(
        offset_ms=HostIndex(), min_silence_ms=np.ma.array(100), vad_gain=HostIndex()
    )
    config = tr._vad.new_detector.call_args.args[0]
    assert type(config.min_silence_ms) is int and config.min_silence_ms == 100


def test_stream_rejects_invalid_limits_before_reading_models(backend, monkeypatch):
    engine = Transcriber()
    verify = Mock(side_effect=AssertionError("invalid configuration read a model"))
    monkeypatch.setattr("bvr.asr.service.verify_stream_vad", verify)
    common = (False, True, np.bool_(True), np.nan, np.inf, -np.inf, 10**400, "1", 1j)
    common += (np.timedelta64(3, "ns"), np.timedelta64(3, "ps"))
    for field, more in (
        ("min_silence_ms", (0, -1, 1.25, 134217727, np.ma.array(100, mask=True))),
        ("vad_threshold", (0, 0.01, 1, np.nextafter(1.0, 0.0))),
        ("max_speech_seconds", (0, 0.5, 0.7999, 60.01)),
    ):
        for value in common + more:
            with pytest.raises(ValueError, match=field):
                engine.open_stream(**{field: value})
    for value in common + (1e308,):
        with pytest.raises(ValueError, match="max_speech_seconds"):
            TranscriptionStream(Mock(), Mock(), max_speech_seconds=value)
    for bad in ("false", 0, 1, None, Mock(spec=bool)):
        with pytest.raises(TypeError, match="recover_onset"):
            engine.open_stream(recover_onset=bad)
        with pytest.raises(TypeError, match="recover_onset"):
            TranscriptionStream(Mock(), Mock(), recover_onset=bad)
    with pytest.raises(TypeError, match="semantic_policy"):
        engine.open_stream(semantic_policy=False)
    verify.assert_not_called()
    engine._vad.new_detector.assert_not_called()
    assert not engine._stream_semantic_loaded


def test_stream_preserves_valid_native_boundaries_and_numpy_scalars(backend):
    transcriber = Transcriber(num_threads=np.int16(2))
    for threshold, silence, limit in (
        (0.0101, np.int32(1), 0.8),
        (np.float32(0.9999), np.uint32(134217720), np.int8(60)),
    ):
        transcriber.open_stream(
            vad_threshold=threshold, min_silence_ms=silence, max_speech_seconds=limit
        )
        config = transcriber._vad.new_detector.call_args.args[0]
        assert type(config.vad_threshold) is float
        assert type(config.max_speech_seconds) is float
        assert type(config.min_silence_ms) is int
        assert config.min_silence_ms == silence
        assert config.max_speech_seconds == limit
        assert config.vad_threshold == threshold


def test_invalid_numeric_settings_fail_before_asr_setup(monkeypatch):
    setup = Mock(side_effect=AssertionError("invalid arguments reached model setup"))
    monkeypatch.setattr("bvr.asr.service.ensure_asr_models", setup)
    for n in (
        0,
        True,
        np.bool_(True),
        1.5,
        np.inf,
        np.nan,
        2**31,
        np.ma.array(2, mask=True),
    ):
        with pytest.raises(ValueError, match="num_threads"):
            Transcriber(num_threads=n)
    with pytest.raises(TypeError, match="stream_semantic_policy"):
        Transcriber(stream_semantic_policy={})
    setup.assert_not_called()


def test_semantic_cut_policy_requires_finite_parameters_and_exact_counts():
    for field in vars(SemanticCutPolicy()):
        for bad in (np.nan, np.inf, 1e308, True, np.bool_(False), "1", 1j):
            with pytest.raises(ValueError, match=field):
                SemanticCutPolicy(**{field: bad})
    for invalid in (1.5, np.ma.array(4, mask=True)):
        with pytest.raises(ValueError, match="min_safe_windows"):
            SemanticCutPolicy(min_safe_windows=invalid)
    policy = SemanticCutPolicy(
        min_safe_windows=np.int16(4),
        window_seconds=np.int16(3),
        hop_seconds=np.float32(1),
        min_active_seconds=np.int16(3),
    )
    assert type(policy.min_safe_windows) is int
    assert policy.window_seconds * 16000 == policy.min_active_seconds * 16000 == 48000


def test_stream_checks_tagger_size_only_for_enabled_semantics(backend, monkeypatch):
    short = SemanticCutPolicy(window_seconds=1359 / 16000, hop_seconds=1 / 16000)
    with pytest.raises(ValueError, match="1360"):
        Transcriber(stream_semantic_policy=short)
    assert not backend.init_calls
    verify = Mock()
    monkeypatch.setattr("bvr.asr.service.verify_stream_vad", verify)
    engine = Transcriber()
    with pytest.raises(ValueError, match="1360"):
        engine.open_stream(semantic_policy=short)
    assert not engine._stream_semantic_loaded
    verify.assert_not_called()
    engine._vad.new_detector.assert_not_called()
    disabled = Transcriber(stream_semantic=False, stream_semantic_policy=short)
    assert disabled.open_stream(semantic_policy=short)._semantic_gate is None


def test_stream_uses_shorter_vad_defaults_and_allows_overrides(backend):
    """流式转写默认用更短的端点窗口，也允许调用方按环境覆盖喵。"""
    transcriber = Transcriber()
    transcriber.open_stream()
    default = transcriber._vad.new_detector.call_args.args[0]
    assert default.vad_threshold == 0.5
    assert default.min_silence_ms == 200
    assert default.max_speech_seconds == 8.0

    transcriber.open_stream(
        vad_threshold=0.7, min_silence_ms=120, max_speech_seconds=4.0
    )
    override = transcriber._vad.new_detector.call_args.args[0]
    assert override.vad_threshold == 0.7
    assert override.min_silence_ms == 120
    assert override.max_speech_seconds == 4.0
    stream = transcriber.open_stream(offset_ms=500)
    assert stream._offset_ms == 500


def test_stream_vad_gain_rejects_bad_options_before_loading(backend, monkeypatch):
    check = Mock()
    monkeypatch.setattr("bvr.asr.service.verify_stream_vad", check)
    engine = Transcriber()
    for value in (
        False,
        True,
        np.bool_(True),
        0,
        -1,
        3,
        32,
        4.0,
        "4",
        None,
        np.timedelta64(4, "ms"),
        np.ma.array(4, mask=True),
    ):
        with pytest.raises(ValueError, match="vad_gain"):
            engine.open_stream(vad_gain=value)
    check.assert_not_called()
    engine._vad.new_detector.assert_not_called()
    assert not engine._stream_semantic_loaded


@pytest.mark.parametrize("gain", [1, 2, np.uint64(4), 8, 16])
def test_stream_vad_gain_only_changes_detection(backend, gain):
    engine = Transcriber(stream_semantic=False)
    native = engine._vad.new_detector.return_value
    native.empty.return_value = True
    native.is_speech_detected.return_value = True
    stream = engine.open_stream(vad_gain=gain, offset_ms=500)
    if gain == 1:
        assert stream._vad is native
    gate = Mock(max_trailing_samples=512)
    gate.accept.return_value = None
    stream._semantic_gate = gate
    original = np.repeat(
        np.array([0.015625, -0.25, 0.375, -1.0, 1.1, -0.03125], "f"), 512
    )[:-7]
    pcm = original.copy()
    assert stream.accept(pcm[:301]) == ()
    assert stream.accept(pcm[301:]) == ()
    assert stream.activity.speech_detected
    assert stream.activity.started_ms == 500
    np.testing.assert_array_equal(pcm, original)
    tagged = np.concatenate([c.args[0] for c in gate.accept.call_args_list])
    np.testing.assert_array_equal(tagged, original[: 5 * 512])
    pcm.fill(0)  # 调用方可复用输入缓冲。
    boosted = np.pad(original, (0, 7)).reshape(-1, 512)
    boosted *= np.minimum([16, 4, 2, 1, 1, 16], int(gain))[:, None]
    native.front = SimpleNamespace(start=0, samples=boosted.ravel())
    native.empty.side_effect = [False, True]
    (row,) = stream.flush()
    assert (row.start_ms, row.end_ms) == (500, 500 + round(len(original) / 16))
    assert stream.flush() == ()
    calls = native.accept_waveform.call_args_list
    np.testing.assert_array_equal([c.args[0] for c in calls], boosted)
    decoded = backend.create_stream.return_value.accept_waveform.call_args.args[1]
    np.testing.assert_array_equal(decoded, original)


@pytest.mark.parametrize("trailing", [0, 3])
def test_vad_gain_replays_original_samples_after_cut(backend, monkeypatch, trailing):
    """原生硬切预热和语义切点后的重放都必须重新走同一增益，解码一次原声。"""
    engine = Transcriber(stream_semantic=False)
    vad = engine._vad.new_detector.return_value
    monkeypatch.setattr("bvr.asr.stream.sherpa_onnx.VoiceActivityDetector", Mock)
    stream = engine.open_stream(vad_gain=4, max_speech_seconds=1.6)
    received, ready = [], []
    vad.current_segment = SimpleNamespace(start=0)
    vad.accept_waveform.side_effect = received.append
    vad.is_speech_detected.return_value = True
    vad.empty.side_effect = lambda: not ready
    vad.pop.side_effect = ready.clear
    vad.reset.side_effect = received.clear

    def expose():
        ready.append(True)
        vad.front = SimpleNamespace(start=0, samples=np.concatenate(received))

    vad.flush.side_effect = expose
    if trailing:
        gate = Mock(max_trailing_samples=trailing * 512)
        gate.accept.side_effect = (
            [None] * 49
            + [SemanticCut(SemanticCutKind.BACKGROUND, trailing_samples=trailing * 512)]
            + [None] * 5
        )
        stream._semantic_gate = gate
    x = np.linspace(-0.15, 0.15, 55 * 512, dtype=np.float32)
    split = (50 - trailing) * 512
    (a,) = stream.accept(x)
    vad.reset.assert_called_once_with()
    start = split if trailing else split - 32 * 512
    np.testing.assert_array_equal(np.concatenate(received), x[start:] * 4)
    (b,) = stream.flush()
    assert stream._vad is vad
    assert (a.start_ms, a.end_ms, b.start_ms, b.end_ms) == (
        0,
        split // 16,
        split // 16,
        len(x) // 16,
    )
    calls = backend.create_stream.return_value.accept_waveform.call_args_list
    np.testing.assert_array_equal(calls[0].args[1], x[:split])
    np.testing.assert_array_equal(calls[1].args[1], x[split:])


def test_vad_gain_wraparound_and_reset_are_sample_exact(backend, monkeypatch):
    from bvr.asr._stream_gain import LevelDetector

    monkeypatch.setattr(
        "bvr.asr._stream_gain.detector_buffer_seconds", lambda config: 1
    )
    engine = Transcriber(stream_semantic=False)
    native = engine._vad.new_detector.return_value
    detector = LevelDetector(native, SimpleNamespace(sample_rate=1600), 4)
    x = np.linspace(0, 0.25, 4 * 512, dtype=np.float32)
    for frame in x.reshape(-1, 512):
        detector.accept_waveform(frame)

    def read(start, size):
        native.front = SimpleNamespace(start=start, samples=np.zeros(size, "f"))
        return detector.front.samples

    stored = read(1501, 530)
    np.testing.assert_array_equal(stored, x[1501:2031])
    np.testing.assert_array_equal(read(448, 1600), x[448:])
    assert not len(read(2048, 0))
    with pytest.raises(ModelError, match="VAD"):
        read(np.ma.array(1501, mask=True), 530)
    for start, length in ((-1, 1), (447, 2), (2048, 1), (True, 1), (501.5, 2)):
        with pytest.raises(ModelError, match="VAD"):
            read(start, length)
    detector.reset()
    with pytest.raises(ModelError, match="VAD"):
        read(0, 1)
    detector.accept_waveform(-x[:512])
    np.testing.assert_array_equal(read(0, 512), -x[:512])
    np.testing.assert_array_equal(stored, x[1501:2031])


def _continuous_stream(cap=8.0):
    stream = Transcriber().open_stream(
        track_id="mic", speaker_id="alice", offset_ms=197, max_speech_seconds=cap
    )
    pcm = np.linspace(0.1, 0.5, round(cap * 16000) // 512 * 512, dtype=np.float32)
    vad = stream._vad
    vad.is_speech_detected.return_value = True
    vad.empty.return_value = True
    vad.front = SimpleNamespace(start=0, samples=pcm)

    def expose_segment():
        vad.empty.side_effect = [False, True]

    vad.flush.side_effect = expose_segment
    return stream, pcm


@pytest.mark.parametrize(
    "cap, pad",
    [(0.8, 0), (4.99, 0), (5, 1600), (7.9, 1600), (8, 1600), (10, 1600), (10.01, 0)],
)
def test_stream_hard_cut_pads_only_model_input(backend, cap, pad):
    stream, pcm = _continuous_stream(cap)
    result = backend.create_stream.return_value.result
    result.text, result.tokens = "猫。", ["猫", "。"]
    result.timestamps = [0.25, len(pcm) / 16000 + 0.04]
    assert stream.accept(pcm[:-1]) == ()
    (row,) = stream.accept(pcm[-1:])
    end = 197 + len(pcm) // 16
    assert (row.start_ms, row.end_ms, row.track_id, row.speaker_id) == (
        197,
        end,
        "mic",
        "alice",
    )
    assert [t.time_ms for t in row.tokens] == [447, end]
    assert stream.activity.speech_ms == len(pcm) // 16
    assert stream.activity.spans == (SpeechSpan(197, end),)
    assert stream.flush() == stream.flush() == ()
    assert backend.decode_stream.call_count == 1
    received = backend.create_stream.return_value.accept_waveform.call_args.args[1]
    np.testing.assert_array_equal(received, np.pad(pcm, (0, pad)))
    frames = stream._vad.accept_waveform.call_args_list
    np.testing.assert_array_equal(np.concatenate([c.args[0] for c in frames]), pcm)


@pytest.mark.parametrize("reason", ["semantic", "natural", "flush", "offline"])
def test_stream_only_pads_an_actual_hard_cut(backend, reason):
    stream, pcm = _continuous_stream()
    vad = stream._vad
    frames = len(pcm) // 512
    if reason == "semantic":
        gate = Mock(max_trailing_samples=0)
        gate.accept.side_effect = [None] * (frames - 1) + [
            SemanticCut(SemanticCutKind.BACKGROUND)
        ]
        stream._semantic_gate = gate
    elif reason == "natural":
        vad.is_speech_detected.side_effect = [True] * (frames - 1) + [False]
        vad.empty.side_effect = [True] * (frames - 1) + [False, True]
    elif reason == "flush":
        pcm = pcm[:-1]
    if reason == "offline":
        rows = Transcriber().transcribe((pcm, 16000))
    else:
        rows = stream.accept(pcm) + stream.flush()
    assert len(rows) == backend.decode_stream.call_count == 1
    received = backend.create_stream.return_value.accept_waveform.call_args.args[1]
    np.testing.assert_array_equal(received, pcm)


@pytest.mark.parametrize("late", ["字", "%", "👋", "I"])
def test_stream_retries_only_unpadded_audio_for_late_content(backend, late):
    stream, pcm = _continuous_stream()
    padded, original = Mock(), Mock()
    # 比末尾晚不到一毫秒，舍入后再比较会漏判。
    padded.result = SimpleNamespace(text=late, tokens=[late], timestamps=[8.0001])
    original.result = backend.create_stream.return_value.result
    backend.create_stream.side_effect = [padded, original]
    (row,) = stream.accept(pcm)
    assert (row.text, row.end_ms, row.tokens[0].time_ms) == ("猫", 8197, 447)
    assert stream.flush() == () and backend.decode_stream.call_count == 2
    np.testing.assert_array_equal(original.accept_waveform.call_args.args[1], pcm)
    assert stream.activity.speech_ms == 8000


@pytest.mark.parametrize("timestamps", [[], [np.nan], [np.inf]])
def test_stream_padding_does_not_hide_model_errors(backend, timestamps):
    stream, pcm = _continuous_stream()
    backend.create_stream.return_value.result.timestamps = timestamps
    with pytest.raises(ModelError, match="时间戳"):
        stream.accept(pcm)
    assert backend.decode_stream.call_count == 1


def test_stream_reports_error_if_retry_has_invalid_timestamps(backend):
    stream, pcm = _continuous_stream()
    padded, original = Mock(), Mock()
    padded.result = SimpleNamespace(text="字", tokens=["字"], timestamps=[8.04])
    original.result = SimpleNamespace(text="字", tokens=["字"], timestamps=[])
    backend.create_stream.side_effect = [padded, original]
    with pytest.raises(ModelError, match="时间戳"):
        stream.accept(pcm)
    assert backend.decode_stream.call_count == 2


def test_stream_semantic_gate_is_optional_and_wired_when_model_available(backend):
    """标签模型缺失时保持原有 VAD 路径，可用时按策略接入语义安全门控喵。"""

    class FakeAssessor:
        def probabilities(self, samples, sample_rate=16000):
            return {}

    transcriber = Transcriber()
    assert transcriber.stream_semantic is True
    # 测试缓存里没有音效标签模型，离线路径应直接退回 VAD，不尝试联网。
    assert transcriber._get_stream_semantic() is None
    assert transcriber.open_stream()._semantic_gate is None

    transcriber._stream_semantic = FakeAssessor()
    transcriber._stream_semantic_loaded = True
    policy = SemanticCutPolicy(window_seconds=0.5, hop_seconds=0.25)
    session = transcriber.open_stream(semantic_policy=policy)
    assert session._semantic_gate is not None
    assert session._semantic_gate._policy == policy

    disabled = Transcriber(stream_semantic=False)
    assert disabled._get_stream_semantic() is None


def test_stream_activity_tracks_speech_start_end_and_offset():
    """逐块读取活动状态即可知道何时在说话、何时结束以及累计语音时长喵。"""

    class ScriptedVad:
        """按 512 帧返回预设语音状态的假 VAD。"""

        def __init__(self, states):
            self.states = list(states)
            self.index = 0
            self.queue = []
            self.received = 0
            self.current = False
            self.segment_start = 0
            self.segment_len = 0

        def accept_waveform(self, frame):
            self.current = self.states[self.index]
            self.index += 1
            self.received += len(frame)
            if self.current:
                if self.segment_len == 0:
                    self.segment_start = self.received - len(frame)
                self.segment_len += len(frame)
            elif self.segment_len:
                self.queue.append(
                    SimpleNamespace(
                        start=self.segment_start,
                        samples=[0.1] * self.segment_len,
                    )
                )
                self.segment_len = 0

        def empty(self):
            return not self.queue

        @property
        def front(self):
            return self.queue[0]

        def pop(self):
            self.queue.pop(0)

        def flush(self):
            if self.segment_len:
                self.queue.append(
                    SimpleNamespace(
                        start=self.segment_start,
                        samples=[0.1] * self.segment_len,
                    )
                )
                self.segment_len = 0
            self.current = False

        def is_speech_detected(self):
            return self.current

    # 2 帧静音、3 帧语音、2 帧静音，每帧 32 ms。
    states = [False, False, True, True, True, False, False]
    vad = ScriptedVad(states)
    stream = TranscriptionStream(vad, lambda samples, start: None, offset_ms=1000)
    assert stream.activity == SpeechActivity()
    assert stream.activity.contains_speech is False

    frame = np.zeros(512, np.float32)
    stream.accept(frame)
    stream.accept(frame)
    assert stream.activity.speech_detected is False
    assert stream.activity.contains_speech is False
    assert stream.activity.speech_ms == 0

    # 第 3 帧进入语音：当前段从 64 ms 开始，加 offset 后是 1064 ms。
    stream.accept(frame)
    assert stream.activity.speech_detected is True
    assert stream.activity.contains_speech is True
    assert stream.activity.started_ms == 1064
    assert stream.activity.active_ms == 32
    assert stream.activity.spans == ()
    assert stream.activity.speech_ms == 32

    stream.accept(frame)
    stream.accept(frame)
    assert stream.activity.speech_detected is True
    assert stream.activity.started_ms == 1064
    assert stream.activity.active_ms == 96
    assert stream.activity.speech_ms == 96

    # 第 6 帧语音结束：本块给出完整区间，当前不再处于语音中。
    stream.accept(frame)
    assert stream.activity.speech_detected is False
    assert stream.activity.contains_speech is True
    assert stream.activity.started_ms is None
    assert stream.activity.active_ms == 0
    assert stream.activity.spans == (SpeechSpan(1064, 1160),)
    assert stream.activity.speech_ms == 96

    # 一次喂入整段也要得到相同的起止和累计时长。
    whole = TranscriptionStream(
        ScriptedVad(states), lambda samples, start: None, offset_ms=1000
    )
    whole.accept(np.zeros(512 * len(states), np.float32))
    assert whole.activity.speech_detected is False
    assert whole.activity.spans == (SpeechSpan(1064, 1160),)
    assert whole.activity.speech_ms == 96


def test_stream_force_cuts_continuous_speech_at_max_segment():
    """持续背景声没有静音端点时，达到单段上限也要强制产出定稿字幕喵。"""

    class ContinuousSpeechVad:
        """一直判定为语音、只能靠 flush 收口的假 VAD。"""

        def __init__(self):
            self._queue = []
            self._speech = False
            self._start = 0
            self._length = 0
            self._received = 0
            self.flushes = 0

        def accept_waveform(self, frame):
            if not self._speech:
                self._speech = True
                self._start = self._received
                self._length = 0
            self._received += len(frame)
            self._length += len(frame)

        def empty(self):
            return not self._queue

        @property
        def front(self):
            return self._queue[0]

        def pop(self):
            self._queue.pop(0)

        def flush(self):
            self.flushes += 1
            if self._speech and self._length:
                self._queue.append(
                    SimpleNamespace(
                        start=self._start,
                        samples=[0.1] * self._length,
                    )
                )
                self._speech = False
                self._length = 0

        def is_speech_detected(self):
            return self._speech

        @property
        def current_segment(self):
            return SimpleNamespace(
                start=self._start,
                samples=[0.1] * self._length,
            )

    vad = ContinuousSpeechVad()

    def decode(samples, start):
        return Utterance(
            "mic",
            None,
            round(start * 1000 / 16000),
            round((start + len(samples)) * 1000 / 16000),
            "喂",
            "zh",
            (),
        )

    stream = TranscriptionStream(vad, decode, max_speech_seconds=8.0)
    pcm = np.full(16000 * 9, 0.1, np.float32)
    # 每 100 ms 喂一次，模拟宿主连续送入麦克风分块。
    live = []
    completed_spans = []
    for offset in range(0, len(pcm), 1600):
        live.extend(stream.accept(pcm[offset : offset + 1600]))
        completed_spans.extend(stream.activity.spans)
    assert len(live) == 1
    assert (live[0].start_ms, live[0].end_ms) == (0, 8000)
    assert vad.flushes == 1
    assert tuple(completed_spans) == (SpeechSpan(0, 8000),)
    # 强制收口会结束当前语音段；后续帧重新开始累计下一段。
    assert stream.activity.speech_detected is True
    assert stream.activity.started_ms == 8000
    # 9 秒里只有 281 个完整 512 点帧，剩下 128 点留在尾巴里等 flush。
    assert stream.activity.active_ms == 992
    assert stream.activity.spans == ()
    assert stream.activity.speech_ms == 8992

    tail = stream.flush()
    assert len(tail) == 1
    assert (tail[0].start_ms, tail[0].end_ms) == (8000, 9000)
    assert stream.activity.speech_detected is False
    assert stream.activity.started_ms is None
    assert stream.activity.active_ms == 0
    assert stream.activity.spans == (SpeechSpan(8000, 9000),)
    # 尾帧补齐检测，只有真实的 128 个采样计入活动时长。
    assert stream.activity.speech_ms == 9000


def test_silero_segmenter_new_detector_accepts_stream_config(monkeypatch, tmp_path):
    """VAD 可用单独的流式配置新建检测器，不需要重新加载模型喵。"""
    model = tmp_path / "silero_vad.onnx"
    model.write_bytes(b"fake")
    captured = []

    class FakeDetector:
        def __init__(self, config, buffer_size_in_seconds=30):
            captured.append((config, buffer_size_in_seconds))

    monkeypatch.setattr("bvr.vad.sherpa_onnx.VoiceActivityDetector", FakeDetector)
    segmenter = SileroSegmenter(model, EngineConfig(max_speech_seconds=30))
    stream_config = EngineConfig(
        max_speech_seconds=8.0,
        min_silence_ms=200,
        vad_threshold=0.6,
    )
    segmenter.new_detector(stream_config)
    config, buffer_size = captured[-1]
    assert config.silero_vad.max_speech_duration == 8.0
    assert config.silero_vad.min_silence_duration == pytest.approx(0.2)
    assert config.silero_vad.threshold == pytest.approx(0.6)
    assert buffer_size == 32


@pytest.fixture
def progress_project(tmp_path):
    sf.write(tmp_path / "a.wav", np.full(64000, 0.2, np.float32), 16000)
    tracks = [
        {
            "track_id": "a",
            "file": "a.wav",
            "kind": "speech",
            "clips": [
                {"start_ms": 0, "end_ms": 900},
                {"start_ms": 3000, "end_ms": 3800},
            ],
        },
        {"track_id": "b", "file": "a.wav", "kind": "speech"},
    ]
    (tmp_path / "timeline.json").write_text(
        json.dumps({"schema_version": "bvr.timeline.v1", "tracks": tracks}),
        encoding="utf-8",
    )
    return tmp_path


def _check_project_events(events, *, finished=True):
    assert all(event.stage == "decode" for event in events)
    values = [event.fraction for event in events]
    assert values == sorted(values) and values[0] == 0.08
    assert sum(v == 1.0 for v in values) == int(finished)
    assert all(v <= 0.99 or v == 1.0 for v in values)


def test_project_progress_resets_after_success_and_failures(
    backend, progress_project, monkeypatch
):
    events, published = [], []
    target = progress_project / "timeline.asr.json"

    def report(event):
        events.append(event)
        if event.fraction == 1:
            published.append(target.read_bytes() if target.exists() else None)

    engine = Transcriber(progress=report)
    assert events[0].fraction == 0 and events[-1].fraction == 0.08
    initial = engine.progress_tracker
    events.clear()
    first = engine.transcribe_project(progress_project, write=False)
    _check_project_events(events)
    assert [len(t["utterances"]) for t in first["tracks"]] == [2, 1]
    assert published == [None] and "写入" not in events[-1].detail
    events.clear()
    assert engine.transcribe_project(progress_project) == first
    _check_project_events(events)
    saved = target.read_bytes()
    assert published == [None, saved]
    for method in ("decode", "publish"):
        events.clear()
        with monkeypatch.context() as patch:
            if method == "decode":
                patch.setattr(
                    backend.decode_stream, "side_effect", RuntimeError(method)
                )
            else:
                patch.setattr(
                    "bvr.asr.project_io.os.replace",
                    Mock(side_effect=RuntimeError(method)),
                )
            with pytest.raises(RuntimeError, match=method):
                engine.transcribe_project(progress_project)
        _check_project_events(events, finished=False)
        assert target.read_bytes() == saved and engine.progress_tracker is initial
    events.clear()
    backend.create_stream.return_value.result.text = "。"
    result = engine.transcribe_project(progress_project)
    assert all(not t["utterances"] for t in result["tracks"])
    _check_project_events(events)
    assert published == [None, saved, target.read_bytes()]
    assert saved != published[-1] and engine.progress_tracker is initial


def test_project_progress_on_empty_tracks_and_callback_failure(
    backend, progress_project
):
    events = []
    fail = True

    def report(event):
        if event.stage == "decode":
            events.append(event)
            if fail and 0.1 < event.fraction < 1.0:
                raise RuntimeError("progress unavailable")

    engine = Transcriber(progress=report)
    target = progress_project / "timeline.asr.json"
    target.write_bytes(b"{}")
    with pytest.raises(RuntimeError, match="progress unavailable"):
        engine.transcribe_project(progress_project)
    _check_project_events(events, finished=False)
    assert target.read_bytes() == b"{}"
    fail = False
    for tracks in [
        [],
        [{"kind": "speech", "track_id": "a", "file": "a.wav", "clips": []}],
    ]:
        events.clear()
        (progress_project / "timeline.json").write_text(
            json.dumps({"schema_version": "bvr.timeline.v1", "tracks": tracks}),
            encoding="utf-8",
        )
        engine.transcribe_project(progress_project, write=False)
        _check_project_events(events)
        assert target.read_bytes() == b"{}"


@pytest.mark.parametrize("mode", ["nested", "nested_error", "worker"])
def test_project_callback_can_reenter_without_sharing_or_locking_progress(
    backend, progress_project, mode
):
    runs = {}
    threads = set()

    def report(event):
        if event.stage != "decode":
            return
        tracker = engine.progress_tracker
        threads.add(get_ident())
        runs.setdefault(tracker, []).append(event)
        if tracker is not next(iter(runs)) and mode == "nested_error":
            raise RuntimeError("nested failure")
        if len(runs) == 1 and event.fraction > 0.08:
            assert tracker.active_stage == "decode"
            if mode == "worker":
                future = pool.submit(
                    engine.transcribe_project, progress_project, write=False
                )
                future.result(timeout=5)
            elif mode == "nested_error":
                with pytest.raises(RuntimeError, match="nested failure"):
                    engine.transcribe_project(progress_project, write=False)
            else:
                engine.transcribe_project(progress_project, write=False)
            assert (
                engine.progress_tracker is tracker and tracker.active_stage == "decode"
            )

    with ThreadPoolExecutor(max_workers=1) as pool:
        engine = Transcriber(progress=report)
        initial = engine.progress_tracker
        engine.transcribe_project(progress_project)
    assert engine.progress_tracker is initial and initial not in runs
    outer, inner = runs.values()
    _check_project_events(outer)
    _check_project_events(inner, finished=mode != "nested_error")
    assert len(threads) == (2 if mode == "worker" else 1)


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_final_project_event_cannot_undo_publication(
    backend, progress_project, write, failure, caplog
):
    events, trackers = [], []

    def report(event):
        if event.stage == "decode":
            events.append(event)
            trackers.append(engine.progress_tracker)
            if event.fraction == 1:
                raise failure("terminal callback")

    engine = Transcriber(progress=report)
    initial = engine.progress_tracker
    if failure is RuntimeError:
        result = engine.transcribe_project(progress_project, write=write)
        assert result["tracks"][0]["utterances"]
        assert "进度回调失败" in caplog.text
    else:
        with pytest.raises(failure):
            engine.transcribe_project(progress_project, write=write)
    _check_project_events(events)
    assert (progress_project / "timeline.asr.json").exists() is write
    assert engine.progress_tracker is initial and trackers[-1].active_stage is None


@pytest.mark.parametrize("project", [False, True])
@pytest.mark.parametrize("use_json", [False, True])
@pytest.mark.parametrize("failure", [None, "write", "flush"])
def test_cli_reports_success_once_and_only_after_stdout(
    backend, progress_project, project, use_json, failure, capsys, monkeypatch
):
    source = progress_project if project else progress_project / "a.wav"
    args = ["transcribe", str(source), "--progress", "--offline"]
    if use_json:
        args.append("--json")
    output = Mock(spec=["write", "flush"])
    if failure:
        getattr(output, failure).side_effect = BrokenPipeError("output closed")
    with monkeypatch.context() as patch:
        patch.setattr("sys.stdout", output)
        status = main(args)
    assert status == int(failure is not None)
    stderr = capsys.readouterr().err
    events = [e for line in stderr.splitlines() if (e := decode_progress(line))]
    assert events[0].fraction == 0
    assert sum(e.fraction == 1 for e in events) == int(not failure)
    if failure:
        assert "output closed" in stderr
        assert all(e.fraction <= 0.99 for e in events)
    else:
        assert events[-1].fraction == 1
        output.flush.assert_called_once()
        text = "".join(c.args[0] for c in output.write.call_args_list)
        if use_json:
            assert json.loads(text)["tracks" if project else "utterances"]
        else:
            assert ("timeline.asr.json" if project else "猫") in text
    assert (progress_project / "timeline.asr.json").exists() is project


@pytest.mark.parametrize("configured", [True, False])
def test_project_progress_override_is_local_to_one_call(
    backend, progress_project, configured
):
    outer, inner, default = [], [], []
    engine = Transcriber(progress=default.append if configured else None)
    initial = engine.progress_tracker
    default.clear()

    def report(event):
        outer.append(event)
        if len(outer) != 1:
            return
        current = engine.progress_tracker
        engine.transcribe_project(progress_project, write=False)
        assert engine.progress_tracker is current
        engine.transcribe_project(progress_project, write=False, progress=inner.append)
        assert engine.progress_tracker is current

    engine.transcribe_project(progress_project, write=False, progress=report)
    _check_project_events(outer)
    _check_project_events(inner)
    if configured:
        _check_project_events(default)
    else:
        assert not default
    assert engine.progress_tracker is initial

    with pytest.raises(RuntimeError, match="first"):
        engine.transcribe_project(
            progress_project,
            write=False,
            progress=Mock(side_effect=RuntimeError("first")),
        )
    assert engine.progress_tracker is initial
    default.clear()
    engine.transcribe_project(progress_project, write=False)
    if configured:
        _check_project_events(default)
    else:
        assert not default


def test_project_progress_override_is_isolated_between_threads(
    backend, progress_project
):
    engine = Transcriber()
    first, second = [], []

    def report(event):
        first.append(event)
        if len(first) == 1:
            with ThreadPoolExecutor(1) as pool:
                pool.submit(
                    engine.transcribe_project,
                    progress_project,
                    write=False,
                    progress=second.append,
                ).result(timeout=5)

    engine.transcribe_project(progress_project, write=False, progress=report)
    _check_project_events(first)
    _check_project_events(second)
    assert engine.progress_tracker is None


@pytest.mark.parametrize(
    "options,start",
    [
        ({}, 10),
        ({"recover_onset": False}, 110),
        ({"recover_onset": np.bool_(True)}, 10),
    ],
)
def test_recover_onset_moves_token_clock_once_but_never_flush_padding(
    backend, options, start
):
    offset = 2**40
    stream = Transcriber().open_stream(offset_ms=offset, **options)
    pcm = np.linspace(-0.5, 0.5, 8501, dtype=np.float32)
    pcm[:1760] *= 0.05
    vad = stream._vad
    vad.empty.return_value = True
    assert stream.accept(pcm) == ()
    vad.front = SimpleNamespace(start=1760, samples=np.pad(pcm[1760:], (0, 203)))
    vad.empty.side_effect = [False, True]
    (caption,) = stream.flush()
    assert caption.start_ms == offset + start
    assert caption.tokens[0].time_ms == offset + start + 250
    assert caption.end_ms == offset + round(len(pcm) / 16)
    _, seen = backend.create_stream.return_value.accept_waveform.call_args.args
    np.testing.assert_array_equal(seen, pcm[start * 16 :])


def _pulse_train(n):
    pcm = np.zeros(n, dtype=np.float32)
    # 非整数周期和脉宽，离散后相邻周期或宽度相差一个样本。
    pcm[112:] = np.where(np.arange(n - 112) * 7 % 16000 < 16, -0.25, 0)
    return pcm


@pytest.mark.parametrize("options", [{}, {"quiet_vad": True}, {"reduce_echo": True}])
def test_vad_discards_regular_pulses_only_before_recognition(
    backend, options, monkeypatch
):
    engine = Transcriber()
    report = Mock()
    pcm = _pulse_train(32000)
    echo = Mock(side_effect=AssertionError("纯脉冲不需要回声估计"))
    monkeypatch.setattr("bvr.asr.service.reduce_window_echo", echo)
    assert engine.transcribe((pcm, 16000), progress=report, **options) == ()
    assert report.call_args.args[0] == 1.0
    echo.assert_not_called()
    backend.create_stream.assert_not_called()


def test_explicit_clips_bypass_pulse_check_but_missing_clips_use_vad(backend, tmp_path):
    engine = Transcriber()
    pcm = _pulse_train(16000)
    sf.write(tmp_path / "track.wav", pcm, 16000)
    tracks = [
        {"kind": "speech", "track_id": key, "file": "track.wav"}
        for key in ("auto", "selected")
    ]
    tracks[1]["clips"] = [{"start_ms": 0, "end_ms": 1000}]
    manifest = {"schema_version": "bvr.timeline.v1", "tracks": tracks}
    (tmp_path / "timeline.json").write_text(json.dumps(manifest), encoding="utf-8")
    auto, selected = engine.transcribe_project(tmp_path, write=False)["tracks"]
    assert not auto["utterances"]
    assert len(selected["utterances"]) == backend.decode_stream.call_count == 1
    np.testing.assert_array_equal(
        backend.create_stream.return_value.accept_waveform.call_args.args[1], pcm
    )


def test_pulse_only_hard_cut_preserves_activity_and_next_word(backend):
    stream, pcm = _continuous_stream()
    pcm[:] = _pulse_train(len(pcm))
    assert stream.accept(pcm[:-1]) == stream.accept(pcm[-1:]) == ()
    assert stream.activity.spans == (SpeechSpan(197, 8197),)
    assert stream.activity.speech_ms == 8000
    backend.create_stream.assert_not_called()

    # 重启后 VAD 回看，既不能把已处理的脉冲送回下一段，也不能吞掉尾段。
    tail = np.linspace(0.001, -0.04, 5251, dtype=np.float32)
    context = len(pcm) - stream._vad_base_sample
    stream._vad.empty.side_effect = None
    stream._vad.front = SimpleNamespace(
        start=0, samples=np.concatenate((pcm[len(pcm) - context :], tail))
    )
    assert stream.accept(tail) == ()
    (row,) = stream.flush()
    assert (row.start_ms, row.end_ms, row.tokens[0].time_ms) == (8197, 8525, 8447)
    assert stream.flush() == ()
    assert backend.decode_stream.call_count == 1
    np.testing.assert_array_equal(
        backend.create_stream.return_value.accept_waveform.call_args.args[1], tail
    )


@pytest.mark.parametrize("recover", [False, True])
def test_flush_checks_actual_window_including_recovered_onset(backend, recover):
    engine = Transcriber()
    stream = engine.open_stream(recover_onset=recover)
    pcm = _pulse_train(10001)
    # 脉冲前导中哪怕只有一个低电平采样不是原码值，也不能据此删除整段。
    pcm[161] = -1 / 32768
    vad = stream._vad
    vad.empty.return_value = True
    assert stream.accept(pcm) == ()
    vad.front = SimpleNamespace(start=1760, samples=np.pad(pcm[1760:], (0, 239)))
    vad.empty.side_effect = [False, True]
    rows = stream.flush()
    assert len(rows) == backend.decode_stream.call_count == int(recover)
    assert stream.flush() == ()
    if recover:
        assert rows[0].start_ms == 10
        np.testing.assert_array_equal(
            backend.create_stream.return_value.accept_waveform.call_args.args[1],
            pcm[160:],
        )
