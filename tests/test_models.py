"""模型清单与离线校验：校验和、文件大小、缺失与损坏的区分都要对喵。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock

import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.asr import Transcriber
from bvr.asr import service as asr
from bvr.decomposer import service as decomposition
from bvr.errors import ModelChecksumError, ModelError, ModelUnavailableError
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
    monkeypatch.setattr(
        sync, "ASR_CORE_ASSETS", tuple(map(install, sync.ASR_CORE_ASSETS))
    )
    archive = sync.AUDIO_TAGGER_ARCHIVE
    members = tuple((name, install(asset)) for name, asset in archive.members)
    monkeypatch.setattr(sync, "AUDIO_TAGGER_ARCHIVE", replace(archive, members=members))
    return tmp_path


@pytest.fixture
def stream_cache(installed_models, monkeypatch):
    """只替换原生推理，保留核心和可选文件的真实校验。"""
    monkeypatch.setattr(asr, "SileroSegmenter", Mock())
    monkeypatch.setattr(asr, "SemanticAssessor", Mock())
    monkeypatch.setattr(asr.sherpa_onnx.OfflineRecognizer, "from_sense_voice", Mock())
    monkeypatch.setattr(sync, "_DownloadLock", Mock(side_effect=AssertionError))
    return installed_models


@pytest.mark.parametrize("use_env", [False, True])
def test_model_root_bound_before_asr_callbacks(stream_cache, monkeypatch, use_env):
    nested = stream_cache / "host" / "job"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested.parent)
    monkeypatch.setenv("BVR_MODELS_DIR", "..")

    def move(_):
        monkeypatch.chdir(nested)
        monkeypatch.setenv("BVR_MODELS_DIR", "empty")

    engine = Transcriber(
        models_dir=None if use_env else "..", auto_download=False, progress=move
    )
    assert engine.open_stream()._semantic_gate is not None
    assert engine._models_root == stream_cache.resolve()
    assert (
        asr.SemanticAssessor.call_args.args[0]
        == engine._models_root / AUDIO_TAGGER_MODEL.filename
    )


def test_only_valid_model_paths_may_traverse_dotdot(stream_cache):
    tmp_path = stream_cache
    valid = tmp_path / "mounted"
    valid.mkdir()
    target = tmp_path / "new" / "cache"
    assert (
        storage.resolve_models_dir(valid / ".." / "new" / "cache") == target.resolve()
    )
    assert not target.parent.exists()
    file = tmp_path / "file"
    file.touch()
    callback = Mock()
    for path in (file, file / "..", tmp_path / "missing" / "..", "bad\0"):
        with pytest.raises(ModelError):
            Transcriber(models_dir=path, auto_download=False, progress=callback)
    callback.assert_not_called()
    asr.SileroSegmenter.assert_not_called()


def test_decomposer_binds_gallery_and_model_alias_before_progress(
    stream_cache, monkeypatch
):
    host = stream_cache / "host"
    host.mkdir()
    real = stream_cache / "real"
    real.mkdir()
    gallery = stream_cache / "gallery.db"
    gallery.touch()
    alias = host / "link"
    try:
        alias.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("directory links unavailable")
    monkeypatch.chdir(host)
    open_gallery = Mock()
    monkeypatch.setattr(Decomposer, "_open_identity_gallery", open_gallery)
    monkeypatch.setattr(decomposition, "SileroSegmenter", Mock())
    monkeypatch.setattr(
        decomposition, "load_speaker_embedder", lambda *_: (Mock(), "id")
    )

    def move(_):
        alias.unlink(missing_ok=True)
        monkeypatch.chdir(real)

    cfg = DecompositionConfig(
        auto_download=False,
        single="speech",
        voiceprint_model="campplus",
        enable_diarization=False,
        enable_target_extraction=False,
        enable_blind_speaker_separation=False,
    )
    split = Decomposer(
        cfg, models_dir="link/..", gallery_path="link/../gallery.db", progress=move
    )
    open_gallery.assert_called_once_with(gallery.resolve())
    assert split.models.campplus.parent == split._models_dir == stream_cache.resolve()
    unavailable = Decomposer(cfg, models_dir=stream_cache, gallery_path="bad\0")
    assert unavailable._gallery_warning and unavailable._gallery is None
    open_gallery.assert_called_once()

    def replace_file(_):
        backup = gallery.with_suffix(".saved")
        if not backup.exists():
            gallery.rename(backup)
            gallery.touch()

    switched = Decomposer(
        cfg, models_dir=stream_cache, gallery_path=gallery, progress=replace_file
    )
    assert switched._gallery is None and switched._gallery_warning
    open_gallery.assert_called_once()


@pytest.mark.parametrize(
    "problem", ["none", "absent", "partial", "labels", "weights", "runtime"]
)
def test_optional_semantic_checked_once_across_streams(
    stream_cache, monkeypatch, caplog, problem
):
    engine = Transcriber(models_dir=stream_cache, auto_download=False)
    model = stream_cache / AUDIO_TAGGER_MODEL.filename
    labels = stream_cache / AUDIO_TAGGER_LABELS.filename
    if problem in ("partial", "absent"):
        labels.unlink()
    if problem == "absent":
        model.unlink()
    if problem in ("labels", "weights"):
        path = model if problem == "weights" else labels
        path.write_bytes(b"x" * path.stat().st_size)
    if problem == "runtime":
        asr.SemanticAssessor.side_effect = RuntimeError("unavailable")
    verify = Mock(wraps=asr.stream_semantic_files)
    monkeypatch.setattr(asr, "stream_semantic_files", verify)
    barrier = Barrier(4, timeout=10)

    def start(_):
        barrier.wait()
        return engine.open_stream()._semantic_gate is not None

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(start, range(4))) == [problem == "none"] * 4
    verify.assert_called_once()
    assert asr.SemanticAssessor.call_count == int(problem in ("none", "runtime"))
    assert caplog.text.count("已退回 VAD") == int(problem not in ("none", "absent"))
    assert not (stream_cache / ".models.lock").exists()


@pytest.mark.parametrize("missing", [True, False])
def test_stream_requires_valid_vad_even_when_semantic_disabled(
    stream_cache, monkeypatch, missing
):
    monkeypatch.setattr(asr, "stream_semantic_files", Mock(side_effect=AssertionError))
    engine = Transcriber(
        models_dir=stream_cache, auto_download=False, stream_semantic=False
    )
    assert engine.open_stream()._semantic_gate is None
    path = stream_cache / SILERO_VAD_MODEL.filename
    if missing:
        path.unlink()
    else:
        path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(ModelUnavailableError if missing else ModelChecksumError):
        engine.open_stream()
    engine._vad.new_detector.assert_called_once()


def test_unreadable_required_vad_stops_before_native_load(stream_cache, monkeypatch):
    engine = Transcriber(models_dir=stream_cache, auto_download=False)
    monkeypatch.setattr(storage, "file_sha256", Mock(side_effect=PermissionError))
    with pytest.raises(ModelError, match="Silero VAD"):
        engine.open_stream()
    engine._vad.new_detector.assert_not_called()
    asr.SemanticAssessor.assert_not_called()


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
