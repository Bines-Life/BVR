"""模型清单与离线校验：校验和、文件大小、缺失与损坏的区分都要对喵。"""

from __future__ import annotations

import pytest

from bvr.errors import ModelChecksumError, ModelUnavailableError
from bvr.models import (
    AUDIO_TAGGER_LABELS,
    AUDIO_TAGGER_MODEL,
    CAMPPUS_MODEL,
    GTCRN_MODEL,
    MODEL_ASSETS,
    SILERO_VAD_MODEL,
    TITANET_LARGE_MODEL,
    WESPEAKER_EN_R34_LM_MODEL,
    ensure_models,
    model_status,
)
from bvr.models.manifest import ASR_ASSETS


def test_manifest_pins_checksums_and_sizes() -> None:
    """清单里要包含这几个核心模型，每个条目都得钉死 sha256、大小和 https 地址。"""
    assert {
        CAMPPUS_MODEL,
        SILERO_VAD_MODEL,
        TITANET_LARGE_MODEL,
        GTCRN_MODEL,
        WESPEAKER_EN_R34_LM_MODEL,
    }.issubset(MODEL_ASSETS)
    for asset in MODEL_ASSETS:
        assert len(asset.sha256) == 64
        assert asset.size > 0
        assert asset.url.startswith("https://")


def test_asr_assets_include_stream_semantic_tagger() -> None:
    """ASR 专用资产要包含流式语义门控依赖的 AudioSet 标签模型和标签表喵。"""
    assert AUDIO_TAGGER_MODEL in ASR_ASSETS
    assert AUDIO_TAGGER_LABELS in ASR_ASSETS


def test_status_reports_missing_models_without_network(tmp_path) -> None:
    """空目录下查状态：不联网，每个资产都报一条，且全部标成不存在、无效。"""
    rows = model_status(tmp_path)
    assert len(rows) == len(MODEL_ASSETS)
    assert {r["key"] for r in rows} == {a.key for a in MODEL_ASSETS}
    assert "convtasnet_libri3mix_16k" in {r["key"] for r in rows}
    assert all(not row["present"] and not row["valid"] for row in rows)


def test_offline_mode_distinguishes_missing_and_corrupt_models(tmp_path) -> None:
    """离线模式下：文件缺失抛 ModelUnavailableError，文件在但内容坏掉抛 ModelChecksumError。"""
    with pytest.raises(ModelUnavailableError):
        ensure_models(
            tmp_path, include_denoiser=False, include_semantic=False, download=False
        )
    # 写一份假内容顶替 CAMPPUS 权重，校验和必然对不上。
    (tmp_path / CAMPPUS_MODEL.filename).write_bytes(b"corrupt")
    with pytest.raises(ModelChecksumError):
        ensure_models(
            tmp_path, include_denoiser=False, include_semantic=False, download=False
        )
