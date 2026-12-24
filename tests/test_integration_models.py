"""真实 embedding 模型回归：注册、识别、核验，外加噪声必须被拒喵。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import (
    AnalysisStatus,
    EngineConfig,
    RecognitionStatus,
    VerificationStatus,
    VoiceprintEngine,
)


@pytest.mark.integration
@pytest.mark.parametrize("embedding_model", ["eres2net_base", "wespeaker_en_r34_lm"])
def test_real_models_enroll_identify_verify_and_reject_noise(
    tmp_path, embedding_model: str
) -> None:
    """同一人两段注册后可识别，另一人被判 NO_MATCH，纯噪声则判成无语音或低质量。"""
    if os.environ.get("BVR_RUN_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_INTEGRATION=1 to run model integration tests")
    audio_dir = Path(os.environ["BVR_TEST_AUDIO_DIR"])
    models_dir = Path(os.environ["BVR_MODELS_DIR"])
    # 前两段是同一个人，第三段是另一个人，三份素材缺一不可。
    first = audio_dir / "speaker1_a_cn_16k.wav"
    same = audio_dir / "speaker1_b_cn_16k.wav"
    other = audio_dir / "speaker2_a_cn_16k.wav"
    if not all(path.is_file() for path in (first, same, other)):
        pytest.skip("reference speaker audio fixtures are unavailable")

    engine = VoiceprintEngine(
        EngineConfig(
            auto_download=False,
            num_threads=2,
            embedding_model=embedding_model,
        ),
        models_dir=models_dir,
        gallery_path=tmp_path / "voices.sqlite3",
    )
    # 注册两段：样本数要对得上，有效时长至少 3 秒。
    enrolled = engine.enroll("alice", [first, same])
    assert enrolled.sample_count == 2
    assert enrolled.accepted_seconds >= 3.0

    identified = engine.identify(first)
    assert identified.status is RecognitionStatus.IDENTIFIED
    assert identified.speaker_id == "alice"

    # 拿另一个人的音频去核验 alice，必须不通过。
    different = engine.verify("alice", other)
    assert different.status is VerificationStatus.NO_MATCH
    assert different.verified is False

    # 固定种子的高斯白噪声当反例，VAD 或质量门槛至少得拦住一个。
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(32000).astype(np.float32) * 0.05
    noise_path = tmp_path / "noise.wav"
    sf.write(noise_path, noise, 16000)
    rejected = engine.analyze(noise_path)
    assert rejected.status in {AnalysisStatus.NO_SPEECH, AnalysisStatus.LOW_QUALITY}
