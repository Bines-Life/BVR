"""macOS 和 Windows runner 共用的 CPU 冒烟测试喵。"""

from __future__ import annotations

import json
import os
from itertools import pairwise
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt

from bvr.asr import SemanticCutPolicy, SpeechSpan, Transcriber, TranscriptionStream
from bvr.config import EngineConfig
from bvr.models import ensure_asr_models, file_sha256
from bvr.models.manifest import SENSE_VOICE_MODEL, SILERO_VAD_MODEL
from bvr.timeline import TimelineClip
from bvr.vad import SileroSegmenter


@pytest.fixture(scope="module")
def pinned_asr(tmp_path_factory):
    if os.getenv("BVR_RUN_ASR_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_ASR_INTEGRATION=1 to run the pinned ASR fixture")
    root = ensure_asr_models()
    # 优先用本地指定的 wav，否则从模型仓库同目录下把固定测试音频抓下来。
    if local := os.getenv("BVR_ASR_TEST_WAV"):
        wav = Path(local)
    else:
        wav = tmp_path_factory.mktemp("asr") / "zh.wav"
        with urlopen(
            SENSE_VOICE_MODEL.url.rsplit("/", 1)[0] + "/test_wavs/zh.wav", timeout=60
        ) as resp:
            wav.write_bytes(resp.read())
    # 哈希锁死，确保测的是同一份固定样本而不是被换过的文件喵。
    assert (
        file_sha256(wav)
        == "b77f1794fe374a0ba1ee1dc458bfaf9349496cbbfc32780c50ba3c5a7ad8e373"
    )
    return root, wav


@pytest.mark.integration
def test_real_media_timestamp_gap_keeps_second_phrase_aligned(pinned_asr, tmp_path):
    from fractions import Fraction

    import av

    root, wav = pinned_asr
    x, sr = sf.read(wav, dtype="int16")
    gap = round(sr * 1.3)
    path = tmp_path / "meeting.mkv"
    with av.open(str(path), "w") as container:
        output = container.add_stream("pcm_s16le", rate=sr)
        output.layout = "mono"
        for stamp in (0, len(x) + gap):
            frame = av.AudioFrame.from_ndarray(x[None, :], format="s16", layout="mono")
            frame.sample_rate = sr
            frame.pts = stamp
            frame.time_base = Fraction(1, sr)
            for packet in output.encode(frame):
                container.mux(packet)
        for packet in output.encode():
            container.mux(packet)

    engine = Transcriber(models_dir=root, auto_download=False, num_threads=2)
    padded = np.concatenate((x, np.zeros(gap, dtype=x.dtype), x))
    expected = engine.transcribe((padded, sr))
    assert len(expected) == 2
    assert expected[1].start_ms > (len(x) + gap) * 1000 / sr
    assert engine.transcribe(path) == engine.transcribe(path.read_bytes()) == expected
    second = [
        TimelineClip(round((len(x) + gap) * 1000 / sr), round(len(padded) * 1000 / sr))
    ]
    selected = engine.transcribe(path, clips=second)
    assert selected and selected == engine.transcribe((padded, sr), clips=second)


@pytest.mark.integration
def test_relative_models_survive_working_directory_change(
    pinned_asr, tmp_path, monkeypatch
):
    root, wav = (path.resolve() for path in pinned_asr)
    monkeypatch.chdir(root.parent)
    engine = Transcriber(
        models_dir=root.name,
        auto_download=False,
        progress=lambda _: monkeypatch.chdir(tmp_path),
    )
    stream = engine.open_stream()
    assert stream._semantic_gate is not None
    x, rate = sf.read(wav, dtype="int16")
    assert rate == 16000
    rows = stream.accept(x) + stream.flush()
    assert "早上9点至下午5点" in "".join(r.text for r in rows)


@pytest.mark.integration
def test_real_sensevoice_file_pcm_and_endpoints(pinned_asr):
    """验证真实 SenseVoice 模型的文件转写、流式分片输入和时间戳区间都正确。"""
    root, wav = pinned_asr
    engine = Transcriber(models_dir=root, auto_download=False)
    rows = engine.transcribe(wav)
    assert "早上9点至下午5点" in "".join(r.text for r in rows)
    assert all(r.language == "zh" and r.tokens for r in rows)
    x, sr = sf.read(wav, dtype="int16")
    assert sr == 16000
    # 按 1103 点这种非整块的奇数长度喂流式接口，最后补 1 秒静音逼出尾部结果。
    stream = engine.open_stream(track_id="mic", speaker_id="alice", offset_ms=10000)
    plain = engine.open_stream(
        track_id="mic", speaker_id="alice", offset_ms=10000, recover_onset=False
    )
    live, original = [], []
    for i in range(0, len(x), 1103):
        chunk = x[i : i + 1103]
        live.extend(stream.accept(chunk))
        original.extend(plain.accept(chunk))
        assert len(live) == len(original)
        assert stream.activity == plain.activity
    silence = np.zeros(sr, np.int16)
    live.extend(stream.accept(silence))
    original.extend(plain.accept(silence))
    assert len(live) == len(original)
    assert stream.activity == plain.activity
    assert "早上9点至下午5点" in "".join(r.text for r in live)
    assert "早上9点至下午5点" in "".join(r.text for r in original)
    assert stream.flush() == plain.flush() == ()
    assert stream.activity == plain.activity
    # 该样本的自然端点有完整的 100 ms 未解码起音，终点和收口时机保持不变。
    assert live[0].start_ms + 100 == original[0].start_ms
    assert live[-1].end_ms == original[-1].end_ms
    for r in live:
        assert r.track_id == "mic" and r.speaker_id == "alice"
        # 偏移量 10000 ms 要算进去，结束时间最多多出补静音的那 1000 ms。
        assert 10000 <= r.start_ms < r.end_ms <= 10000 + round(len(x) / 16) + 1000
        assert all(r.start_ms <= t.time_ms <= r.end_ms for t in r.tokens)
    tail = engine.open_stream(offset_ms=1000)
    assert tail.accept(x[: 3 * sr + 131]) == ()
    final = tail.flush()
    # 尾部时间戳不能超过偏移 1000 ms 加上 3.008 秒音频。
    assert final and final[-1].end_ms <= 4008 and tail.flush() == ()
    assert engine.transcribe((np.zeros(16001, np.float32), 16000)) == ()

    # VAD 的起音可能回看几百毫秒。首句从真实解码起点起算，不得超过上限。
    limited = engine.open_stream(offset_ms=10000, max_speech_seconds=3.2)
    first, second = limited.accept(x) + limited.flush()
    # 硬切不扩窗，从同一段录音未经起音恢复的 VAD 起点开始。
    assert first.start_ms == original[0].start_ms
    assert first.end_ms == second.start_ms
    assert second.end_ms == live[-1].end_ms
    for row in (first, second):
        assert 0 < row.end_ms - row.start_ms <= 3200
        assert all(row.start_ms <= t.time_ms <= row.end_ms for t in row.tokens)
    # 去除句末标点后，固定样本中的时间短语不能因硬切重复或丢字。
    assert "早上9点至下午5点" in first.text.rstrip("。，,.") + second.text

    # 1.71 秒上限会使模型在 5056–5144 ms 的短尾巴上只返回一个句点。
    short = engine.open_stream(max_speech_seconds=1.71)
    captions = short.accept(x) + short.flush()
    assert captions and all(any(c.isalnum() for c in u.text) for u in captions)
    assert "下午5点" in "".join(r.text for r in captions)
    assert short.activity.speech_ms > 0 and short.flush() == ()

    # 该样本到 1040 ms 时恰在残留半帧确认语音。
    partial = engine.open_stream(offset_ms=1000)
    assert partial.accept(x[: 1040 * 16]) == ()
    assert not partial.activity.contains_speech
    assert partial.flush()
    assert partial.activity.spans == (SpeechSpan(2024, 2040),)
    assert partial.activity.speech_ms == 16


@pytest.mark.integration
def test_network_pcm_and_numpy_timing_match_native_stream(pinned_asr):
    root, wav = pinned_asr
    engine = Transcriber(models_dir=root, auto_download=False, num_threads=np.int16(1))
    pcm, rate = sf.read(wav, dtype="int16")
    assert rate == 16000
    network = np.frombuffer(pcm.astype(">i2").tobytes(), dtype=">i2")
    assert not network.flags.writeable
    offset = 2**32 - 1

    def run(x, start, step, limit):
        stream = engine.open_stream(offset_ms=start, max_speech_seconds=limit)
        rows = []
        for i in range(0, len(x), step):
            rows.extend(stream.accept(x[i : i + step]))
        rows.extend(stream.flush())
        assert rows and stream.flush() == ()
        assert all(
            offset <= r.start_ms < r.end_ms <= offset + round(len(x) / 16) for r in rows
        )
        return rows, stream.activity.speech_ms

    for limit in (0.8, 8, 60):
        baseline = run(pcm, offset, 512, limit)
        assert run(network, np.uint32(offset), 1117, limit) == baseline
    assert "早上9点至下午5点" in "".join(r.text for r in baseline[0])


@pytest.mark.integration
def test_stream_vad_gain_keeps_silero_clock_and_original_pcm(pinned_asr):
    root, wav = pinned_asr
    engine = Transcriber(models_dir=root, auto_download=False, stream_semantic=False)
    original, rate = sf.read(wav, dtype="float32")
    assert rate == 16000
    quiet = original / 4
    reference = engine.open_stream(max_speech_seconds=3.2)
    enhanced = engine.open_stream(max_speech_seconds=3.2, vad_gain=4)
    windows, control = [], []

    def capture(pcm, log):
        def decode(samples, start):
            end = start + len(samples)
            np.testing.assert_array_equal(samples, pcm[start:end])
            log.append((start, end))

        return decode

    reference._decode = capture(original, control)
    enhanced._decode = capture(quiet, windows)
    for i in range(0, len(original), 1103):
        reference.accept(original[i : i + 1103])
        enhanced.accept(quiet[i : i + 1103])
        assert reference.activity == enhanced.activity
        assert control == windows
    assert reference.flush() == enhanced.flush() == ()
    assert reference.activity == enhanced.activity
    assert windows == control
    assert len(windows) >= 2 and windows[0][1] == windows[1][0]


@pytest.mark.integration
def test_audio_tagger_minimum_window_on_sample_clock(pinned_asr, monkeypatch):
    root, wav = pinned_asr
    engine = Transcriber(models_dir=root, auto_download=False, num_threads=1)
    pcm, rate = sf.read(wav, dtype="float32")
    assert rate == 16000
    short = SemanticCutPolicy(window_seconds=1359 / rate, hop_seconds=1 / rate)
    with pytest.raises(ValueError, match="1360"):
        engine.open_stream(semantic_policy=short)
    assert not engine._stream_semantic_loaded
    assessor = engine._get_stream_semantic()
    assert assessor is not None
    original = assessor.probabilities
    calls = []

    def measure(x, sr):
        calls.append(len(x))
        return original(x, sr)

    monkeypatch.setattr(assessor, "probabilities", measure)
    for size in (1359.5, 1359.999999, 1360, 1360.5, 1361):
        duration = size / rate
        policy = SemanticCutPolicy(window_seconds=duration, hop_seconds=duration)
        gate = engine.open_stream(semantic_policy=policy)._semantic_gate
        assert gate is not None
        calls.clear()
        gate.accept(pcm[rate : rate + round(size)], active=True)
        assert calls == [round(size)]


@pytest.mark.integration
def test_explicit_clips_ignore_adjacent_speech_and_gap_audio(pinned_asr, tmp_path):
    """前两个静音片段不能因合窗间隙中有语音而产生字幕。"""
    root, wav = pinned_asr
    voice, rate = sf.read(wav, dtype="float32")
    engine = Transcriber(models_dir=root, auto_download=False)
    clips = [TimelineClip(1000, 2000), TimelineClip(2300, 3000)]
    pcm = np.zeros(24 * rate, dtype=np.float32)
    pcm[2 * rate : 2300 * 16] = voice[880 * 16 : 1180 * 16]
    assert engine.transcribe((pcm, rate), clips=clips[:1]) == ()
    assert engine.transcribe((pcm, rate), clips=clips) == ()

    # 同一工程的真实选区仍在原时钟上，独立于前面两个静音片段和补边内容。
    active = TimelineClip(5000, 11000)
    clean = np.zeros_like(pcm)
    clean[5 * rate : 5 * rate + len(voice)] = voice
    expected = engine.transcribe((clean, rate), clips=[active], track_id="speech.a")
    assert len(expected) == 1 and "早上9点至下午5点" in expected[0].text
    pcm[4900 * 16 : 5 * rate] = voice[880 * 16 : 980 * 16]
    pcm[11 * rate : 11100 * 16] = voice[880 * 16 : 980 * 16]
    sf.write(tmp_path / "speech.wav", pcm + clean, rate, subtype="FLOAT")
    track = {
        "track_id": "speech.a",
        "kind": "speech",
        "file": "speech.wav",
        "clips": [
            {"start_ms": c.start_ms, "end_ms": c.end_ms} for c in [*clips, active]
        ],
    }
    manifest = {"schema_version": "bvr.timeline.v1", "tracks": [track]}
    (tmp_path / "timeline.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = engine.transcribe_project(tmp_path, write=False)
    assert result["tracks"][0]["utterances"] == [expected[0].to_dict()]


@pytest.mark.integration
def test_real_sensevoice_keeps_one_number_per_repeated_phrase(pinned_asr):
    """连续三次报时，两次硬切都在数字旁边。原始窗口会把中间的 9 识别两遍。"""
    root, wav = pinned_asr
    x, rate = sf.read(wav, dtype="float32")
    pcm = np.tile(x[600 * 16 : 5200 * 16], 3)
    engine = Transcriber(models_dir=root, auto_download=False, stream_semantic=False)
    stream = engine.open_stream(
        offset_ms=197, max_speech_seconds=6.5, min_silence_ms=750
    )
    rows = []
    for start in range(0, len(pcm), 1103):
        rows.extend(stream.accept(pcm[start : start + 1103]))
    rows.extend(stream.flush())
    assert stream.flush() == ()
    assert len(rows) == 3
    assert all(a.end_ms == b.start_ms for a, b in pairwise(rows))
    assert rows[-1].end_ms <= 197 + round(len(pcm) * 1000 / rate)
    for row in rows:
        times = [t.time_ms for t in row.tokens]
        assert times == sorted(times)
        assert row.start_ms <= times[0] <= times[-1] <= row.end_ms
    text = "".join(c for row in rows for c in row.text if c.isalnum())
    assert text.count("早上9点至下午5点") == text.count("9") == text.count("5") == 3


@pytest.mark.integration
def test_real_quiet_speech_detects_the_whole_time_phrase(pinned_asr):
    """低增益录音曾只剩下午部分，弱语音检测也应保留早上报时。"""
    root, wav = pinned_asr
    x, rate = sf.read(wav, dtype="float32")
    engine = Transcriber(models_dir=root, auto_download=False)
    quiet = x * 0.005
    for samples in (
        quiet,
        quiet + 0.3,
        np.round(quiet * 32768).astype(np.int16),
        np.column_stack([quiet, np.zeros_like(quiet)]),
    ):
        samples.setflags(write=False)
        (row,) = engine.transcribe((samples, rate), offset_ms=463, quiet_vad=True)
        assert "时间早上9点至下午5点" in row.text
        assert 463 <= row.start_ms < 1463
        assert row.end_ms <= 463 + round(len(x) * 1000 / rate)
        assert all(row.start_ms <= t.time_ms <= row.end_ms for t in row.tokens)
    assert engine.transcribe((np.full_like(x, 0.05), rate), quiet_vad=True) == ()
    noise = np.random.default_rng(4).normal(0, 0.0002, len(x)).astype("f4")
    assert engine.transcribe((noise, rate), quiet_vad=True) == ()


@pytest.mark.integration
def test_regular_pulses_keep_silero_activity_without_captions(pinned_asr):
    root, _ = pinned_asr
    engine = Transcriber(models_dir=root, auto_download=False, num_threads=1)
    # 7 Hz、占空比 0.1% 的脉冲列，最后一帧不足 512 点。
    t = np.arange(5 * 16000 + 215) / 16000
    pcm = np.where((t * 7 % 1) < 0.001, 260, 0).astype(np.int16)
    assert engine.transcribe((pcm, 16000)) == ()
    for gain in (1, 4):
        stream = engine.open_stream(vad_gain=gain)
        for start in range(0, len(pcm), 1103):
            assert stream.accept(pcm[start : start + 1103]) == ()
        assert stream.flush() == ()
        assert stream.activity.speech_ms > 0


@pytest.mark.integration
def test_real_quiet_noise_does_not_gain_spurious_words(pinned_asr):
    """只有五个脉冲或起伏的低频噪声时，提升电平曾产生完整单词。"""
    root, _ = pinned_asr
    engine = Transcriber(models_dir=root, auto_download=False, num_threads=1)
    n = 31999
    rng = np.random.default_rng(5)
    clicks = np.zeros(n)
    clicks[rng.integers(n, size=5)] = rng.uniform(-1, 1, 5)
    clicks += rng.normal(size=n) * 1e-6
    low = sosfilt(
        butter(8, (90, 900), btype="bandpass", fs=16000, output="sos"),
        np.random.default_rng(0).normal(size=n),
    )
    low *= np.abs(np.sin(np.arange(n) * 15 / 16000)) ** 3
    t = np.arange(n) / 16000
    hum = np.sin(2 * np.pi * 100 * t) + 0.35 * np.sin(2 * np.pi * 200 * t)
    hum *= np.abs(np.sin(t * 15)) ** 3
    for samples, peak in ((clicks, 6 / 32768), (low, 0.004), (low, 0.02), (hum, 0.008)):
        pcm = (samples / np.max(np.abs(samples)) * peak).astype(np.float32)
        assert engine.transcribe((pcm, 16000), quiet_vad=True) == ()


@pytest.mark.integration
def test_real_silero_pending_endpoint_and_continuous_speech(pinned_asr, capfd):
    """覆盖停止发声到静音确认之间硬切、再次起音及超过原生环形缓冲的连续输入。"""
    root, wav = pinned_asr
    x, rate = sf.read(wav, dtype="float32")
    segmenter = SileroSegmenter(
        root / SILERO_VAD_MODEL.filename, EngineConfig(num_threads=1)
    )

    def run(pcm, limit):
        decoded = []

        def decode(samples, start):
            np.testing.assert_array_equal(samples, pcm[start : start + len(samples)])
            assert 0 < len(samples) <= round(rate * limit)
            assert not decoded or start >= decoded[-1][1]
            decoded.append((start, start + len(samples)))

        config = EngineConfig(
            num_threads=1, max_speech_seconds=limit, min_silence_ms=200
        )
        stream = TranscriptionStream(
            segmenter.new_detector(config), decode, max_speech_seconds=limit
        )
        for pos in range(0, len(pcm), 1103):
            stream.accept(pcm[pos : pos + 1103])
        stream.flush()
        assert "Invalid n:" not in capfd.readouterr().err
        return decoded

    # 4.48 秒在第一句末尾待确认的静音内硬切；1.5 秒先在句中切两次。
    for limit in (4.48, 1.5):
        intervals = run(np.tile(x, 2), limit)
        assert intervals[0][0] < rate
        assert any(len(x) <= start < len(x) + rate for start, _ in intervals)
        assert intervals[-1][1] > len(x) + 5 * rate

    # 连续重复无停顿的 1.375 秒片段，末尾留不足一帧的真实采样。
    continuous = np.tile(x[rate:38000], 24)[:-173]
    chunks = run(continuous, 1.5)
    assert len(chunks) > 20 and chunks[-1][1] == len(continuous)
    assert all(a[1] == b[0] for a, b in pairwise(chunks))


@pytest.mark.integration
def test_coprime_sparse_wav_and_full_pcm_keep_the_same_tokens(pinned_asr, tmp_path):
    """真实选区和两侧脉冲分别位于整数秒，不能改变字幕或时标。"""
    from bvr.audio import load_audio

    root, wav = pinned_asr
    rate = 48001
    voice = load_audio(wav, target_rate=rate).samples
    pcm = np.zeros(17 * rate + 7, dtype=np.float32)
    pcm[3 * rate : 3 * rate + len(voice)] = voice
    pcm[3 * rate - 1] = pcm[9 * rate] = 1.0
    path = tmp_path / "speech.wav"
    sf.write(path, pcm, rate, subtype="FLOAT")
    engine = Transcriber(models_dir=root, auto_download=False, num_threads=1)
    clips = [TimelineClip(3000, 9000)]
    expected = engine.transcribe((pcm, rate), clips=clips, offset_ms=11)
    assert len(expected) == 1 and "早上9点至下午5点" in expected[0].text
    assert (expected[0].start_ms, expected[0].end_ms) == (2911, 9111)
    for source in (path, path.read_bytes()):
        assert engine.transcribe(source, clips=clips, offset_ms=11) == expected


@pytest.mark.integration
def test_real_single_recording_echo_control_preserves_vad_boundaries(pinned_asr):
    root, wav = pinned_asr
    engine = Transcriber(
        models_dir=root, auto_download=False, num_threads=2, stream_semantic=False
    )
    x, rate = sf.read(wav, dtype="float32")
    lag = round(0.36 * rate)
    wet = np.pad(x, (0, lag)) + 0.56 * np.pad(x, (lag, 0))
    wet *= 0.8 / np.max(np.abs(wet))
    original = wet.copy()
    wet.setflags(write=False)
    source = (wet, rate)
    expected = "".join(u.text for u in engine.transcribe(wav))
    plain = engine.transcribe(source, offset_ms=437)
    treated = engine.transcribe(source, reduce_echo=True, offset_ms=437)
    assert "".join(u.text for u in treated) == expected
    assert [(u.start_ms, u.end_ms) for u in treated] == [
        (u.start_ms, u.end_ms) for u in plain
    ]
    assert all(
        u.start_ms <= token.time_ms <= u.end_ms for u in treated for token in u.tokens
    )
    assert engine.transcribe(source, offset_ms=437) == plain
    assert (
        engine.transcribe(source, offset_ms=437, reduce_echo=True, quiet_vad=True)
        == treated
    )
    np.testing.assert_array_equal(wet, original)


@pytest.mark.integration
def test_echo_option_leaves_duplicated_recording_packets_intact(pinned_asr):
    root, wav = pinned_asr
    engine = Transcriber(
        models_dir=root, auto_download=False, use_itn=False, stream_semantic=False
    )
    x, rate = sf.read(wav, dtype="float32")
    block = round(0.108 * rate)
    x = x[round(0.61 * rate) : -round(0.8 * rate)]
    blocks = x[: len(x) // block * block].reshape(-1, block)
    repeated = np.column_stack([blocks, 0.66 * blocks]).reshape(-1)
    source = (repeated, rate)
    baseline = engine.transcribe(source)
    assert baseline
    assert engine.transcribe(source, reduce_echo=True) == baseline


@pytest.mark.integration
def test_review_real_residual_preserves_original_project_time(pinned_asr, tmp_path):
    root, wav = pinned_asr
    x, rate = sf.read(wav, dtype="float32")
    assert rate == 16000
    full = np.concatenate([x, np.zeros(rate, dtype="f"), x])
    first_end = round(1000 * (len(x) + rate / 2) / rate)
    clock = {
        "sample_rate": rate,
        "duration_ms": round(len(full) * 1000 / rate),
        "channels": 1,
    }
    tracks = []
    for kind, render in [
        ("master", "original_master"),
        ("speech", "separated_stem"),
        ("background", "residual_mix"),
    ]:
        file = f"{kind}.wav"
        sf.write(tmp_path / file, full, rate, subtype="FLOAT")
        track = dict(clock, kind=kind, track_id=kind, file=file, render_mode=render)
        if kind == "speech":
            track["clips"] = [{"start_ms": 0, "end_ms": first_end}]
        tracks.append(track)
    project = dict(
        clock, schema_version="bvr.timeline.v1", master_file="master.wav", tracks=tracks
    )
    manifest = tmp_path / "timeline.json"
    manifest.write_text(json.dumps(project))
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    engine = Transcriber(
        models_dir=root, auto_download=False, num_threads=2, stream_semantic=False
    )
    matches = engine.review_uncovered_speech(tmp_path)
    assert matches and matches == engine.review_uncovered_speech(manifest)
    assert all(m.track_id == "background" and m.speaker_id is None for m in matches)
    assert all(
        first_end <= m.start_ms < m.end_ms <= clock["duration_ms"] for m in matches
    )
    assert all(m.start_ms <= t.time_ms <= m.end_ms for m in matches for t in m.tokens)
    assert "".join(m.text for m in matches).count("早上9点至下午5点") == 1
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
