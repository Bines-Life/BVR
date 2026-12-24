"""分解流程的端到端集成测试：多轨工程产出、声纹归属和音乐下对话喵。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import (
    Decomposer,
    DecompositionConfig,
    EngineConfig,
    TrackKind,
    VoiceprintEngine,
)
from bvr.errors import ModelMismatchError
from bvr.evaluation.separation import si_sdr
from bvr.gallery import Gallery


@pytest.mark.integration
def test_real_decomposition_creates_aligned_multitrack_project(tmp_path) -> None:
    """验证真实音频能拆出两路说话和背景，各轨与 master 对齐并清掉旧的转写文件。"""
    if os.environ.get("BVR_RUN_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_INTEGRATION=1 to run decomposition integration tests")
    models_dir = Path(os.environ["BVR_MODELS_DIR"])
    voxlock_dir = Path(os.environ["BVR_VOXLOCK_FIXTURES"])
    combined = voxlock_dir / "zh-combined.wav"
    female = voxlock_dir / "zh-voice-sample-f.wav"
    male = voxlock_dir / "zh-voice-sample-m.wav"
    if not all(path.is_file() for path in (combined, female, male)):
        pytest.skip("VoxLock reference audio fixtures are unavailable")

    output = tmp_path / "project"
    output.mkdir()
    # 预先放一份旧转写，开了 overwrite 之后它必须被删掉而不是继续留着喵。
    previous_transcript = output / "timeline.asr.json"
    previous_transcript.write_text("{}", encoding="utf-8")
    decomposer = Decomposer(
        DecompositionConfig(
            auto_download=False,
            overwrite=True,
            num_threads=2,
            num_speakers=2,
            max_speakers=2,
        ),
        models_dir=models_dir,
    )
    project = decomposer.decompose(combined, output)
    assert not previous_transcript.exists()
    speech = [track for track in project.tracks if track.kind is TrackKind.SPEECH]
    assert len(speech) == 2
    assert any(track.kind is TrackKind.BACKGROUND for track in project.tracks)

    # 所有轨道必须与 master 同采样率、同帧数，时长也一致。
    master_info = sf.info(output / "master.wav")
    for track in project.tracks:
        info = sf.info(output / track.file)
        assert info.samplerate == master_info.samplerate
        assert info.frames == master_info.frames
        assert track.duration_ms == project.duration_ms

    # 用男女声参考做相似度比对，两路输出应该各认领一个性别，且与另一个拉得开差距喵。
    verifier = VoiceprintEngine(
        EngineConfig(auto_download=False, num_threads=2),
        models_dir=models_dir,
        gallery_path=tmp_path / "voices.sqlite3",
    )
    labels = []
    for track in speech:
        female_score = verifier.pair_similarity(female, output / track.file)
        male_score = verifier.pair_similarity(male, output / track.file)
        labels.append("female" if female_score > male_score else "male")
        assert max(female_score, male_score) > 0.45
        assert max(female_score, male_score) - min(female_score, male_score) > 0.08
    assert set(labels) == {"female", "male"}

    timeline = json.loads((output / "timeline.json").read_text(encoding="utf-8"))
    assert timeline["schema_version"] == "bvr.timeline.v1"
    assert len(timeline["tracks"]) == len(project.tracks)


@pytest.mark.integration
def test_overlapping_speakers_are_separated_and_known_identity_is_mapped(
    tmp_path,
) -> None:
    """验证重叠的两个说话人能被拆开，且已注册的 alice 能映射回正确的那条轨。"""
    if os.environ.get("BVR_RUN_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_INTEGRATION=1 to run decomposition integration tests")
    models_dir = Path(os.environ["BVR_MODELS_DIR"])
    audio_dir = Path(os.environ["BVR_TEST_AUDIO_DIR"])
    first = audio_dir / "speaker1_a_cn_16k.wav"
    same = audio_dir / "speaker1_b_cn_16k.wav"
    other = audio_dir / "speaker2_a_cn_16k.wav"
    if not all(path.is_file() for path in (first, same, other)):
        pytest.skip("reference speaker audio fixtures are unavailable")

    gallery_path = tmp_path / "voices.sqlite3"
    voiceprints = VoiceprintEngine(
        EngineConfig(auto_download=False, num_threads=2),
        models_dir=models_dir,
        gallery_path=gallery_path,
    )
    # 用同一个人的两段不同录音注册 alice，增加声纹覆盖喵。
    voiceprints.enroll("alice", [first, same])

    left, sample_rate = sf.read(first, dtype="float32")
    right, _ = sf.read(other, dtype="float32")
    length = max(len(left), len(right))
    # 较短的一路尾部补零后直接相加，再裁到 [-1, 1] 防削波。
    mixture = np.clip(
        np.pad(left, (0, length - len(left))) + np.pad(right, (0, length - len(right))),
        -1.0,
        1.0,
    )
    mixture_path = tmp_path / "overlap.wav"
    sf.write(mixture_path, mixture, sample_rate)

    project = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2, max_speakers=2),
        models_dir=models_dir,
        gallery_path=gallery_path,
    ).decompose(mixture_path, tmp_path / "project")
    speech = [track for track in project.tracks if track.kind is TrackKind.SPEECH]
    assert len(speech) == 2
    # 恰好一条轨挂上 alice，而且至少有一条的归属置信度超过 0.55 喵。
    assert sum(track.speaker_id == "alice" for track in speech) == 1
    assert any(track.identity_score and track.identity_score > 0.55 for track in speech)


@pytest.mark.integration
def test_gallery_guided_pair_matches_an_independent_enrollment_and_two_waveforms(
    tmp_path,
) -> None:
    """验证声纹库引导的配对能认出 alice，且拆出的波形各自更接近自己的参考。"""
    if os.environ.get("BVR_RUN_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_INTEGRATION=1 to run decomposition integration tests")
    models = Path(os.environ["BVR_MODELS_DIR"])
    sources = Path(os.environ["BVR_TEST_AUDIO_DIR"])
    # b 用来注册、a 是待还原的目标、speaker2_a 是另一个干扰说话人喵。
    enrollment, target, other = (
        sources / f"{name}_cn_16k.wav"
        for name in ("speaker1_b", "speaker1_a", "speaker2_a")
    )
    if not all(p.is_file() for p in (enrollment, target, other)):
        pytest.skip("reference speaker audio fixtures are unavailable")
    db = tmp_path / "voices.sqlite3"
    VoiceprintEngine(
        EngineConfig(auto_download=False), models_dir=models, gallery_path=db
    ).enroll("alice", enrollment)
    waves = [sf.read(path, dtype="float32")[0] for path in (target, other)]
    length = max(map(len, waves))
    refs = [np.pad(wave, (0, length - len(wave))) for wave in waves]
    output = tmp_path / "guided"
    project = Decomposer(
        DecompositionConfig(auto_download=False, gallery_guided=True),
        models_dir=models,
        gallery_path=db,
    ).decompose((np.clip(refs[0] + refs[1], -1, 1), 16000), output)
    speech = [c for c in project.tracks if c.kind is TrackKind.SPEECH]
    assert len(speech) == 2 and {c.speaker_id for c in speech} == {"alice", None}
    for track in speech:
        audio, _ = sf.read(output / track.file, dtype="float32")
        # alice 那条对齐 0 号参考，另一条对齐 1 号参考；且要比错配高出 3 dB 以上喵。
        index = 0 if track.speaker_id == "alice" else 1
        score = si_sdr(audio, refs[index])
        assert score >= 0 and score >= si_sdr(audio, refs[1 - index]) + 3


@pytest.mark.integration
def test_real_dialogue_over_music_keeps_two_active_speech_tracks(tmp_path) -> None:
    """验证叠在音乐上的真实对话能保留两条活跃说话轨，且各自的有效片段能量充足。"""
    if os.environ.get("BVR_RUN_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_INTEGRATION=1 to run decomposition integration tests")
    audio_value = os.environ.get("BVR_REAL_CASE_AUDIO", "")
    if not audio_value:
        pytest.skip(
            "set BVR_REAL_CASE_AUDIO to run the real overlaid-dialogue regression"
        )
    audio_path = Path(audio_value)
    if not audio_path.is_file():
        pytest.skip(f"real-case audio is unavailable: {audio_path}")
    models_dir = Path(os.environ["BVR_MODELS_DIR"])

    output = tmp_path / "project"
    project = Decomposer(
        DecompositionConfig(
            auto_download=False,
            num_threads=2,
            max_speakers=8,
        ),
        models_dir=models_dir,
    ).decompose(audio_path, output)
    speech = [track for track in project.tracks if track.kind is TrackKind.SPEECH]

    assert len(speech) == 2
    assert project.metadata["separation_route"] == "music_first:overlap_separation"
    assert project.metadata["max_speakers"] == 8
    assert project.metadata["speakers_extracted"] == 2
    # 残留在音乐里的比例不超过 0.30，且不能出现 crosstalk 回退告警喵。
    assert project.metadata["music_first_overlap_residual_ratio"] <= 0.30
    assert "crosstalk_gate_fallbacks" not in " ".join(project.warnings)
    for track in speech:
        clip_duration = sum(
            (clip.end_ms - clip.start_ms) / 1000.0 for clip in track.clips
        )
        # 说话片段总长要在整段时长的六成以上，但又不能几乎铺满整条轨。
        assert 0.6 <= clip_duration < 0.98 * (project.duration_ms / 1000.0)
        samples, sample_rate = sf.read(output / track.file, dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        # 把所有 clip 区间拼成布尔掩码，只统计这些活跃区间里的 RMS。
        mask = np.zeros(len(samples), dtype=bool)
        for clip in track.clips:
            first = round(clip.start_ms * sample_rate / 1000.0)
            last = round(clip.end_ms * sample_rate / 1000.0)
            mask[first:last] = True
        active_rms = float(np.sqrt(np.mean(np.square(samples[mask]))))
        assert active_rms > 0.01


@pytest.mark.integration
@pytest.mark.parametrize(
    "model", ["wespeaker_en_r34_lm", "eres2net_wespeaker", "titanet_large"]
)
def test_gallery_naming_model_is_independent_of_separation(tmp_path, model) -> None:
    """验证声纹命名用的模型和分离模型互不干扰，且切换兼容库时会重新选身份嵌入器。"""
    if os.environ.get("BVR_RUN_INTEGRATION") != "1":
        pytest.skip("set BVR_RUN_INTEGRATION=1 to run model integration tests")
    models = Path(os.environ["BVR_MODELS_DIR"])
    if (
        model == "titanet_large"
        and not (models / "nemo_en_titanet_large.onnx").is_file()
    ):
        pytest.skip("optional TitaNet-Large weights are unavailable")
    sources = Path(os.environ["BVR_TEST_AUDIO_DIR"])
    first = sources / "speaker1_a_cn_16k.wav"
    query = sources / "speaker1_b_cn_16k.wav"
    if not (first.is_file() and query.is_file()):
        pytest.skip("reference speaker audio fixtures are unavailable")
    db = tmp_path / "en.sqlite3"
    engine = VoiceprintEngine(
        EngineConfig(auto_download=False, embedding_model=model),
        gallery_path=db,
        models_dir=models,
    )
    engine.enroll("alice", first)
    assert engine.identify(query).speaker_id == "alice"
    # 分离器把除说话人外的功能全关掉，只留最基本的单人分离，方便逐字节比对输出喵。
    cfg = DecompositionConfig(
        auto_download=False,
        num_speakers=1,
        max_speakers=1,
        enable_blind_speaker_separation=False,
        enable_target_extraction=False,
        enable_music_separation=False,
        enable_event_tracks=False,
    )
    anonymous_dir, named_dir = tmp_path / "anonymous", tmp_path / "named"
    anonymous = Decomposer(cfg, models_dir=models).decompose(query, anonymous_dir)
    decomposer = Decomposer(cfg, models_dir=models, gallery_path=db)
    named = decomposer.decompose(query, named_dir)
    assert named.metadata["gallery_model"] == model
    assert named.metadata["voiceprint_model"] == "eres2net_base"
    assert any(track.speaker_id == "alice" for track in named.tracks)
    for old, new in zip(anonymous.tracks, named.tracks, strict=True):
        assert old.kind == new.kind
        # 挂不挂声音名字不影响渲染结果，音频必须逐字节一样。
        assert (anonymous_dir / old.file).read_bytes() == (
            named_dir / new.file
        ).read_bytes()
        if new.speaker_id:
            assert model in new.models
    # 重新打开兼容的声纹库时继续沿用它原来的模型；新建的默认库则要绑回原嵌入器喵。
    alternative = decomposer._identity_embedder
    decomposer._open_identity_gallery(db)
    assert decomposer._identity_embedder is alternative
    incompatible = tmp_path / "incompatible.sqlite3"
    Gallery(
        incompatible,
        model_id=engine.embedding_recipe_id,
        model_sha256="changed",
        embedding_dim=alternative.dim,
    )
    with pytest.raises(ModelMismatchError):
        decomposer._open_identity_gallery(incompatible)
    assert decomposer._identity_embedder is alternative
    assert decomposer._gallery.path == db
    # 空的默认库不存在兼容问题，应回落到基础嵌入器及其配置。
    default_db = tmp_path / "default.sqlite3"
    default_db.touch()
    decomposer._open_identity_gallery(default_db)
    assert decomposer._identity_embedder is decomposer._embedder
    assert decomposer._identity_config is decomposer._engine_config
