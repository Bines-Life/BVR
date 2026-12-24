"""轨道认领与命名相关的测试喵：用声纹库给最终片段安名字，还不能动原音频。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr.audio import normalize_level
from bvr.config import EngineConfig
from bvr.decomposer import Decomposer
from bvr.decomposer.types import _SpeechCandidate
from bvr.gallery import Gallery


def test_naming_uses_final_clips_and_gallery_model_without_changing_track(tmp_path):
    """命名要用最终的 clip 和声纹库专用模型，而且不能顺手改掉轨道音频喵。"""
    engine = object.__new__(Decomposer)
    engine._identity_config = EngineConfig(embedding_model="wespeaker_en_r34_lm")
    engine._engine_config = EngineConfig()
    engine._embedder = object()
    captured = []

    def embed(audio, rate):
        """记录被喂进来的采样并固定返回只指向第三维的向量，方便核对取的是哪段音频喵。"""
        captured.append(audio)
        return np.array([0.0, 0.0, 1.0])

    engine._identity_embedder = SimpleNamespace(embed=embed)
    engine._gallery = Gallery(
        tmp_path / "voices.sqlite",
        model_id="test",
        model_sha256="test",
        embedding_dim=3,
    )
    # 维度和聚类嵌入不同；目标声纹只在 0.48 相似度上，刚好过声纹库模型的阈值喵。
    engine._gallery.upsert_profile("alice", np.array([np.sqrt(1 - 0.48**2), 0.0, 0.48]))
    audio = np.sin(np.arange(64000) * 0.27).astype("float32") * 0.1
    cluster = np.array([1.0, 0.0])
    candidate = _SpeechCandidate(
        audio, ((2.0, 3.0, 0.9), (0.0, 1.0, 0.9), (0.5, 1.0, 0.9)), cluster, 0.9, ()
    )
    assert engine._assign_known_identities([candidate]) == []
    assert candidate.speaker_id == "alice"
    assert candidate.identity_score == pytest.approx(0.48)
    # 嵌入用的是按 clip 抽出来再归一化的采样，不是整段原音频。
    np.testing.assert_allclose(
        captured[0], normalize_level(np.r_[audio[:16000], audio[32000:48000]])
    )
    assert candidate.audio is audio and candidate.embedding is cluster
    # clip 太短导致没生成嵌入时，返回原因标签且不重复调用嵌入模型。
    short = replace(candidate, clips=((0.0, 0.1, 0.9),))
    assert engine._assign_known_identities([short]) == [
        "track_identity_embedding_unavailable:1"
    ]
    assert short.speaker_id is None and len(captured) == 1


def test_full_span_render_clip_uses_only_detected_speech_for_naming():
    """整段渲染的轨只拿检测到的语音区间做命名，别把静音也喂给模型喵。"""
    engine = object.__new__(Decomposer)
    engine._identity_config = EngineConfig()
    captured = []

    def embed(samples, _):
        """记录命名时实际传入的采样，并返回固定向量喵。"""
        captured.append(samples)
        return np.array([1.0, 0.0])

    engine._embedder = engine._identity_embedder = SimpleNamespace(embed=embed)
    engine._segmenter = SimpleNamespace(
        segments=lambda *_: [SimpleNamespace(start_sample=16000, end_sample=32000)]
    )
    audio = np.sin(np.arange(48000) * 0.12).astype(np.float32)
    candidate = _SpeechCandidate(
        audio,
        ((0.0, 3.0, 1.0),),
        np.array([0.0, 1.0]),
        1.0,
        (),
        identity_needs_vad=True,
    )
    np.testing.assert_array_equal(
        engine._track_identity_embedding(candidate), [1.0, 0.0]
    )
    np.testing.assert_allclose(captured[0], normalize_level(audio[16000:32000]))
    # 没检测到语音段就返回 None，并且候选自己的 clips 和音频都不能被改。
    engine._segmenter = SimpleNamespace(segments=lambda *_: [])
    assert engine._track_identity_embedding(candidate) is None
    assert candidate.clips == ((0.0, 3.0, 1.0),) and candidate.audio is audio


def test_long_track_uses_bounded_windows_in_gallery_space():
    """长轨在声纹库空间里只取有上限的窗口，每块 2 秒封顶，别整段怼进去喵。"""
    engine = object.__new__(Decomposer)
    engine._identity_config = EngineConfig(full_context_max_seconds=2.0)
    engine._embedder = object()
    sizes = []

    def embed(samples, rate):
        """记录每个窗口的长度，返回固定向量，用来验证长轨确实按窗口切了喵。"""
        sizes.append(len(samples))
        return np.array([0.0, 1.0])

    engine._identity_embedder = SimpleNamespace(embed=embed)
    candidate = _SpeechCandidate(
        np.zeros(80000),
        ((0.0, 3.0, 1.0), (4.0, 5.0, 1.0)),
        np.array([1.0, 0.0]),
        1.0,
        (),
    )
    np.testing.assert_allclose(engine._track_identity_embedding(candidate), [0.0, 1.0])
    # 两个 clip 共 4 秒，按 2 秒上限切成三块：两秒 + 两秒 + 剩余一秒半左右的补零窗口。
    assert sizes == [32000, 32000, 32000]
