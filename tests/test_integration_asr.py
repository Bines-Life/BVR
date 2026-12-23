"""CPU smoke test shared by the macOS and Windows runners."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pytest
import soundfile as sf

from bvr.asr import Transcriber
from bvr.models import ensure_asr_models, file_sha256
from bvr.models.manifest import SENSE_VOICE_MODEL


@pytest.mark.integration
def test_real_sensevoice_file_pcm_and_endpoints(tmp_path):
    if os.getenv("BVR_RUN_ASR_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_ASR_INTEGRATION=1 to run the pinned ASR fixture")
    root = ensure_asr_models()
    if local := os.getenv("BVR_ASR_TEST_WAV"):
        wav = Path(local)
    else:
        wav = tmp_path / "zh.wav"
        with urlopen(
            SENSE_VOICE_MODEL.url.rsplit("/", 1)[0] + "/test_wavs/zh.wav", timeout=60
        ) as resp:
            wav.write_bytes(resp.read())
    assert (
        file_sha256(wav)
        == "b77f1794fe374a0ba1ee1dc458bfaf9349496cbbfc32780c50ba3c5a7ad8e373"
    )
    engine = Transcriber(models_dir=root, auto_download=False)
    rows = engine.transcribe(wav)
    assert "早上九点至下午五点" in "".join(r.text for r in rows)
    assert all(r.language == "zh" and r.tokens for r in rows)
    x, sr = sf.read(wav, dtype="int16")
    assert sr == 16000
    stream = engine.open_stream(track_id="mic", speaker_id="alice", offset_ms=10000)
    live = []
    for i in range(0, len(x), 1103):
        live.extend(stream.accept(x[i : i + 1103]))
    live.extend(stream.accept(np.zeros(sr, np.int16)))
    assert "早上九点至下午五点" in "".join(r.text for r in live)
    assert stream.flush() == ()
    for r in live:
        assert r.track_id == "mic" and r.speaker_id == "alice"
        assert 10000 <= r.start_ms < r.end_ms <= 10000 + round(len(x) / 16) + 1000
        assert all(r.start_ms <= t.time_ms <= r.end_ms for t in r.tokens)
    tail = engine.open_stream(offset_ms=1000)
    assert tail.accept(x[: 3 * sr + 131]) == ()
    final = tail.flush()
    assert final and final[-1].end_ms <= 4008 and tail.flush() == ()
    assert engine.transcribe((np.zeros(16001, np.float32), 16000)) == ()
