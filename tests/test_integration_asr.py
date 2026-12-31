"""macOS 和 Windows runner 共用的 CPU 冒烟测试喵。"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pytest
import soundfile as sf

from bvr.asr import SpeechSpan, Transcriber
from bvr.models import ensure_asr_models, file_sha256
from bvr.models.manifest import SENSE_VOICE_MODEL


@pytest.mark.integration
def test_real_sensevoice_file_pcm_and_endpoints(tmp_path):
    """验证真实 SenseVoice 模型的文件转写、流式分片输入和时间戳区间都正确。"""
    if os.getenv("BVR_RUN_ASR_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_ASR_INTEGRATION=1 to run the pinned ASR fixture")
    root = ensure_asr_models()
    # 优先用本地指定的 wav，否则从模型仓库同目录下把固定测试音频抓下来。
    if local := os.getenv("BVR_ASR_TEST_WAV"):
        wav = Path(local)
    else:
        wav = tmp_path / "zh.wav"
        with urlopen(
            SENSE_VOICE_MODEL.url.rsplit("/", 1)[0] + "/test_wavs/zh.wav", timeout=60
        ) as resp:
            wav.write_bytes(resp.read())
    # 哈希锁死，确保测的是同一份固定样本而不是被换过的文件喵。
    assert (
        file_sha256(wav)
        == "b77f1794fe374a0ba1ee1dc458bfaf9349496cbbfc32780c50ba3c5a7ad8e373"
    )
    engine = Transcriber(models_dir=root, auto_download=False)
    rows = engine.transcribe(wav)
    assert "早上9点至下午5点" in "".join(r.text for r in rows)
    assert all(r.language == "zh" and r.tokens for r in rows)
    x, sr = sf.read(wav, dtype="int16")
    assert sr == 16000
    # 按 1103 点这种非整块的奇数长度喂流式接口，最后补 1 秒静音逼出尾部结果。
    stream = engine.open_stream(track_id="mic", speaker_id="alice", offset_ms=10000)
    live = []
    for i in range(0, len(x), 1103):
        live.extend(stream.accept(x[i : i + 1103]))
    live.extend(stream.accept(np.zeros(sr, np.int16)))
    assert "早上9点至下午5点" in "".join(r.text for r in live)
    assert stream.flush() == ()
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
    assert first.start_ms == live[0].start_ms
    assert first.end_ms == second.start_ms
    assert second.end_ms == live[-1].end_ms
    for row in (first, second):
        assert 0 < row.end_ms - row.start_ms <= 3200
        assert all(row.start_ms <= t.time_ms <= row.end_ms for t in row.tokens)
    # 去除句末标点后，固定样本中的时间短语不能因硬切重复或丢字。
    assert "早上9点至下午5点" in first.text.rstrip("。，,.") + second.text

    # 该样本到 1040 ms 时恰在残留半帧确认语音。
    partial = engine.open_stream(offset_ms=1000)
    assert partial.accept(x[: 1040 * 16]) == ()
    assert not partial.activity.contains_speech
    assert partial.flush()
    assert partial.activity.spans == (SpeechSpan(2024, 2040),)
    assert partial.activity.speech_ms == 16
