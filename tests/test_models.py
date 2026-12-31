"""模型清单与离线校验：校验和、文件大小、缺失与损坏的区分都要对喵。"""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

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
    storage,
    sync,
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


@pytest.fixture
def installed_models(tmp_path, monkeypatch):
    """保留清单中的目录结构，用几字节的权重走实际文件与归档校验。"""

    def install(asset):
        data = asset.key.encode()
        path = tmp_path / asset.filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return replace(asset, size=len(data), sha256=sha256(data).hexdigest())

    for name in ("CAMPPUS_MODEL", "SILERO_VAD_MODEL", "GTCRN_MODEL"):
        monkeypatch.setattr(sync, name, install(getattr(sync, name)))
    archive = sync.AUDIO_TAGGER_ARCHIVE
    members = tuple((name, install(asset)) for name, asset in archive.members)
    monkeypatch.setattr(sync, "AUDIO_TAGGER_ARCHIVE", replace(archive, members=members))
    return tmp_path


def test_offline_missing_cache_is_not_created(tmp_path):
    root = tmp_path / "cache" / "models"
    with pytest.raises(ModelUnavailableError):
        ensure_models(root, download=False)
    assert not root.parent.exists()


@pytest.mark.parametrize("has_lock", [False, True])
def test_offline_never_writes_or_locks_models(installed_models, monkeypatch, has_lock):
    root = installed_models
    lock = root / ".models.lock"
    if has_lock:
        lock.write_bytes(b"other process")
    original_open = Path.open

    def read_only(path, mode="r", *args, **kwargs):
        assert not any(flag in mode for flag in "wax+")
        assert path != lock
        return original_open(path, mode, *args, **kwargs)

    def unexpected(*args, **kwargs):
        pytest.fail("离线校验试图改写模型目录或联网")

    with monkeypatch.context() as guard:
        guard.setattr(Path, "mkdir", unexpected)
        guard.setattr(Path, "open", read_only)
        guard.setattr(sync, "_DownloadLock", unexpected)
        guard.setattr(storage, "urlopen", unexpected)
        paths = ensure_models(root, download=False)
    assert paths.campplus == root / CAMPPUS_MODEL.filename
    assert paths.audio_tagger_model == root / AUDIO_TAGGER_MODEL.filename
    assert paths.audio_tagger_labels == root / AUDIO_TAGGER_LABELS.filename
    assert lock.exists() == has_lock


@pytest.mark.parametrize("asset", [CAMPPUS_MODEL, AUDIO_TAGGER_LABELS])
def test_offline_detects_same_size_corruption(installed_models, asset):
    path = installed_models / asset.filename
    path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(ModelChecksumError):
        ensure_models(installed_models, download=False)
    assert path.read_bytes() == b"x" * len(asset.key)
    assert not (installed_models / ".models.lock").exists()


def test_offline_does_not_repair_partial_or_missing_archive(installed_models):
    root = installed_models
    (root / AUDIO_TAGGER_MODEL.filename).unlink()
    with pytest.raises(ModelChecksumError):
        ensure_models(root, download=False)
    (root / AUDIO_TAGGER_LABELS.filename).unlink()
    with pytest.raises(ModelUnavailableError):
        ensure_models(root, download=False)
    assert not (root / ".models.lock").exists()
    assert not (root / ".downloads").exists()


def test_offline_file_removed_during_checksum(installed_models, monkeypatch):
    original = storage.file_sha256

    def concurrent_removal(path):
        path.unlink()
        return original(path)

    monkeypatch.setattr(storage, "file_sha256", concurrent_removal)
    with pytest.raises(ModelUnavailableError):
        ensure_models(installed_models, download=False)


def test_online_still_creates_cache_and_uses_download_lock(tmp_path, monkeypatch):
    root = tmp_path / "cache" / "models"
    lock = storage._DownloadLock(root / ".models.lock")
    seen = []

    def capture_lock(path):
        assert path == lock.path
        return lock

    def download(asset, folder):
        assert folder == root
        assert lock.path.is_file() and lock.handle is not None
        seen.append(asset.key)

    monkeypatch.setattr(sync, "_DownloadLock", capture_lock)
    monkeypatch.setattr(sync, "_download_asset", download)
    ensure_models(root, include_semantic=False, download=True)
    assert lock.handle is None
    assert seen == [CAMPPUS_MODEL.key, SILERO_VAD_MODEL.key, GTCRN_MODEL.key]
