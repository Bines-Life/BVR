"""模型清单与离线校验：校验和、文件大小、缺失与损坏的区分都要对喵。"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock

import pytest

from bvr import Decomposer, DecompositionConfig, _paths
from bvr.asr import Transcriber
from bvr.asr import service as asr
from bvr.cli import main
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

    for name in (
        "CAMPPUS_MODEL",
        "SILERO_VAD_MODEL",
        "GTCRN_MODEL",
        "ERES2NET_BASE_MODEL",
    ):
        monkeypatch.setattr(sync, name, install(getattr(sync, name)))
    monkeypatch.setattr(
        sync, "ASR_CORE_ASSETS", tuple(map(install, sync.ASR_CORE_ASSETS))
    )
    for key in (
        "AUDIO_TAGGER_ARCHIVE",
        "PYANNOTE_SEGMENTATION_ARCHIVE",
        "VOXLOCK_ARCHIVE",
        "SPLEETER_ARCHIVE",
    ):
        archive = getattr(sync, key)
        members = tuple((name, install(asset)) for name, asset in archive.members)
        monkeypatch.setattr(sync, key, replace(archive, members=members))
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


@pytest.mark.parametrize("env", [False, True])
@pytest.mark.parametrize("force_windows", [False, True])
def test_model_commands_share_the_physical_cache(
    installed_models, monkeypatch, capsys, env, force_windows
):
    root = installed_models.resolve()
    local = root / "host"
    local.mkdir()
    child = root / "child"
    child.mkdir()
    try:
        (local / "link").symlink_to(child, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory links unavailable")
    if force_windows:
        monkeypatch.setattr(_paths, "_WINDOWS", True)
    monkeypatch.chdir(local)
    alias = Path("link/..")
    monkeypatch.setenv("BVR_MODELS_DIR", str(alias) if env else "wrong")
    request = None if env else alias
    options = [] if env else ["--models-dir", str(alias)]
    expected = root if _paths._WINDOWS else alias
    decoy = local / SILERO_VAD_MODEL.filename
    decoy.write_bytes(b"private")
    assert (
        ensure_models(request, download=False).campplus
        == expected / CAMPPUS_MODEL.filename
    )
    assert sync.ensure_asr_models(request, download=False) == expected
    (row,) = model_status(request, assets=(sync.CAMPPUS_MODEL,))
    assert row["valid"] and row["path"] == str(expected / CAMPPUS_MODEL.filename)
    assert main(["models", "status", "--json", *options]) == 0
    assert json.loads(capsys.readouterr().out)[0]["path"] == str(
        expected / MODEL_ASSETS[0].filename
    )
    assert not (root / ".models.lock").exists()

    vad = root / SILERO_VAD_MODEL.filename
    data = vad.read_bytes()
    vad.unlink()
    response = Mock(return_value=BytesIO(data))
    monkeypatch.setattr(storage, "urlopen", response)
    assert main(["models", "download", "--asr-only", "--json", *options]) == 0
    response.assert_called_once()
    assert vad.read_bytes() == data and (root / ".models.lock").is_file()
    assert decoy.read_bytes() == b"private"
    assert not (local / ".models.lock").exists()
    assert not list(root.rglob("*.part"))


@pytest.mark.parametrize("env", [False, True])
@pytest.mark.parametrize(
    "component", ["missing", "file", "broken", "leaf", "link", "nul"]
)
def test_model_commands_reject_invalid_parents_before_lock(
    tmp_path, monkeypatch, component, env
):
    entry = tmp_path / component
    if component in ("file", "leaf"):
        entry.touch()
    elif component in ("broken", "link"):
        try:
            entry.symlink_to(tmp_path / "absent", target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("directory links unavailable")
    path = entry / ".." / "cache"
    if component in ("leaf", "link"):
        path = entry / "cache"
    elif component == "nul":
        path = tmp_path / "bad\0" / "cache"
    if env and component == "nul":
        # 环境变量自身不能含 NUL，模拟默认目录解析器返回的无效路径。
        monkeypatch.setattr(sync, "default_models_dir", lambda: path)
    elif env:
        monkeypatch.setenv("BVR_MODELS_DIR", str(path))
    request = None if env else path
    monkeypatch.setattr(sync, "_DownloadLock", Mock(side_effect=AssertionError))
    monkeypatch.setattr(storage, "urlopen", Mock(side_effect=AssertionError))
    for command in (model_status, ensure_models, sync.ensure_asr_models):
        with pytest.raises(ModelError):
            command(request)
    assert not (tmp_path / "cache").exists()
    if component == "missing":
        assert not entry.exists()


@pytest.mark.skipif(os.name == "nt", reason="需要 POSIX 目录搜索权限")
def test_model_commands_cannot_traverse_inaccessible_parent(tmp_path, monkeypatch):
    denied = tmp_path / "denied"
    denied.mkdir(mode=0o000)
    try:
        if os.access(denied, os.X_OK):
            pytest.skip("当前账户可穿过无权限目录")
        monkeypatch.setattr(sync, "_DownloadLock", Mock(side_effect=AssertionError))
        for command in (model_status, ensure_models, sync.ensure_asr_models):
            with pytest.raises(ModelError):
                command(denied / ".." / "cache")
        assert not (tmp_path / "cache").exists()
    finally:
        denied.chmod(0o700)


def test_model_commands_keep_relative_paths_without_dotdot(
    installed_models, monkeypatch
):
    monkeypatch.chdir(installed_models.parent)
    root = Path(installed_models.name)
    assert ensure_models(root, download=False).campplus == root / CAMPPUS_MODEL.filename
    assert sync.ensure_asr_models(root, download=False) == root
    assert model_status(root)[0]["path"] == str(root / MODEL_ASSETS[0].filename)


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


@pytest.fixture
def separator_cache(installed_models, monkeypatch):
    """模拟宿主已经安装了两个可选 Python 包，保留模型校验，替换原生推理。"""
    monkeypatch.setattr(decomposition, "find_spec", lambda _: object())
    monkeypatch.setattr(
        decomposition, "load_speaker_embedder", lambda *_: (Mock(), "id")
    )
    for name in (
        "SileroSegmenter",
        "SemanticAssessor",
        "SherpaDiarizer",
        "TargetSpeakerExtractor",
        "SepFormerSeparator",
        "SpleeterSeparator",
    ):
        monkeypatch.setattr(decomposition, name, Mock())
    assets = tuple(
        replace(a, size=len(a.key), sha256=sha256(a.key.encode()).hexdigest())
        for a in sync._SEPFORMER_FILES
    )
    monkeypatch.setattr(sync, "_SEPFORMER_FILES", assets)
    monkeypatch.setattr(sync, "_download_asset", Mock(side_effect=AssertionError))
    return installed_models


@pytest.mark.parametrize("single", ["all", "speech"])
def test_missing_optional_separator_preserves_only_the_cpu_default(
    separator_cache, single
):
    root = separator_cache
    cfg = DecompositionConfig(auto_download=False, single=single)
    for empty in (False, True):
        if empty:
            (root / "sepformer_libri3mix").mkdir()
        engine = Decomposer(cfg, models_dir=root)
        assert engine._diarizer is not None and engine._extractor is not None
        assert engine._blind_separator is engine._wideband is None
        assert "缺少 SepFormer 权重" in engine._blind_separation_warning
        assert "bvr models download" in engine._blind_separation_warning
        assert not (root / ".models.lock").exists()
    with pytest.raises(ModelUnavailableError, match="sepformer"):
        ensure_models(root, include_blind_separation=True, download=False)
    (root / SILERO_VAD_MODEL.filename).unlink()
    with pytest.raises(ModelUnavailableError, match=SILERO_VAD_MODEL.key):
        Decomposer(cfg, models_dir=root)


@pytest.mark.parametrize(
    "options",
    [
        {"num_speakers": 1},
        {"num_speakers": 2},
        {"separator_device": "mps"},
        {"provider": "cuda"},
        {"gallery_guided": True},
        {"refine_crowded_speech": True},
        {"continuous_sepformer_stems": True},
        {"recover_dialogue_gaps": True},
        {"enable_diarization": False},
        {"enable_target_extraction": False},
        {"enable_blind_speaker_discovery": False},
        {"single": "vocal"},
        {"single": "remix"},
        {"cinematic_vocals": True},
    ],
)
def test_missing_separator_never_weakens_specialized_modes(separator_cache, options):
    root = separator_cache
    with pytest.raises(ModelUnavailableError, match="sepformer"):
        Decomposer(
            DecompositionConfig(auto_download=False, **options),
            models_dir=root,
            gallery_path=root / "unused",
        )
    decomposition.SepFormerSeparator.assert_not_called()


@pytest.mark.parametrize("i", range(4))
def test_optional_separator_requires_every_file_and_checksum(separator_cache, i):
    root = separator_cache
    cfg = DecompositionConfig(auto_download=False)
    files = [root / a.filename for a in sync._SEPFORMER_FILES]
    files[0].parent.mkdir()
    for file, asset in zip(files, sync._SEPFORMER_FILES, strict=True):
        file.write_bytes(asset.key.encode())
    original = files[i].read_bytes()
    for content in (b"", b"x" * len(original)):
        files[i].write_bytes(content)
        with pytest.raises(ModelChecksumError, match="sepformer"):
            Decomposer(cfg, models_dir=root)
    files[i].unlink()
    with pytest.raises(ModelUnavailableError, match="sepformer"):
        Decomposer(cfg, models_dir=root)
    decomposition.SepFormerSeparator.assert_not_called()
    files[i].write_bytes(original)
    engine = Decomposer(cfg, models_dir=root)
    decomposition.SepFormerSeparator.assert_called_once_with(
        files[0].parent, device="cpu"
    )
    assert not engine._blind_separation_warning
    assert not engine._wideband.available  # 缺宽带不影响已校验的 SepFormer。


@pytest.mark.parametrize(
    "problem", ["directory_link", "file_link", "parent_file", "no_access"]
)
def test_invalid_paths_never_mean_an_absent_separator(
    separator_cache, monkeypatch, problem
):
    root = separator_cache
    directory = root / "sepformer_libri3mix"
    if problem in ("directory_link", "file_link"):
        if problem == "file_link":
            directory.mkdir()
        where = directory if problem == "directory_link" else directory / "masknet.ckpt"
        try:
            where.symlink_to(root / "missing", target_is_directory=where == directory)
        except OSError:
            pytest.skip("symlinks unavailable")
    elif problem == "parent_file":
        directory.touch()
    else:
        lstat = Path.lstat

        def deny(path):
            if path == directory:
                raise PermissionError("forbidden")
            return lstat(path)

        monkeypatch.setattr(Path, "lstat", deny)
    with pytest.raises(ModelError):
        Decomposer(DecompositionConfig(auto_download=False), models_dir=root)
    decomposition.SepFormerSeparator.assert_not_called()


@pytest.mark.parametrize("link", [False, True])
def test_separator_checks_parent_type_before_missing_children(
    separator_cache, monkeypatch, link
):
    root = separator_cache
    directory = root / "sepformer_libri3mix"
    if link:
        target = root / "regular-file"
        target.touch()
        try:
            directory.symlink_to(target)
        except OSError:
            pytest.skip("file symlinks unavailable")
    else:
        directory.touch()

    # Win32 可能把普通文件下的子路径当作缺失文件。父级必须先单独校验。
    calls = []
    lstat = Path.lstat

    def missing_child(path):
        if path.parent == directory:
            calls.append(path)
            raise FileNotFoundError(path)
        return lstat(path)

    monkeypatch.setattr(Path, "lstat", missing_child)
    with pytest.raises(ModelError, match="SepFormer"):
        Decomposer(DecompositionConfig(auto_download=False), models_dir=root)
    assert not calls
    decomposition.SepFormerSeparator.assert_not_called()


def test_optional_separator_accepts_real_directory_link(separator_cache):
    root = separator_cache
    directory = root / "sepformer_libri3mix"
    target = root / "shared"
    target.mkdir()
    try:
        directory.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks unavailable")

    cfg = DecompositionConfig(auto_download=False)
    assert Decomposer(cfg, models_dir=root)._blind_separator is None
    for asset in sync._SEPFORMER_FILES:
        (root / asset.filename).write_bytes(asset.key.encode())
    Decomposer(cfg, models_dir=root)
    decomposition.SepFormerSeparator.assert_called_once_with(directory, device="cpu")


def test_disabled_missing_dependencies_and_download_do_not_probe_optional_cache(
    separator_cache, monkeypatch
):
    root = separator_cache
    cfg = DecompositionConfig(auto_download=False)
    monkeypatch.setattr(
        decomposition, "sepformer_uninstalled", Mock(side_effect=AssertionError)
    )
    disabled = Decomposer(
        replace(cfg, enable_blind_speaker_separation=False), models_dir=root
    )
    assert not disabled._blind_separation_warning
    downloads = []
    monkeypatch.setattr(sync, "_download_asset", lambda a, _: downloads.append(a))
    Decomposer(replace(cfg, auto_download=True), models_dir=root)
    assert downloads == list(sync._SEPFORMER_FILES)
    monkeypatch.setattr(
        decomposition, "find_spec", lambda name: object() if name == "torch" else None
    )
    engine = Decomposer(cfg, models_dir=root)
    assert "install bvr[sepformer]" in engine._blind_separation_warning
    assert engine._blind_separator is None
