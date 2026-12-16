"""Pinned model manifest, local verification, and safe downloads."""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

from .errors import ModelChecksumError, ModelError, ModelUnavailableError


@dataclass(frozen=True)
class ModelAsset:
    key: str
    filename: str
    url: str
    sha256: str
    size: int
    license: str


@dataclass(frozen=True)
class ArchiveAsset:
    key: str
    filename: str
    url: str
    sha256: str
    size: int
    license: str
    members: tuple[tuple[str, ModelAsset], ...]


CAMPPUS_MODEL = ModelAsset(
    key="campplus",
    filename="campplus_zh-cn_16k.onnx",
    url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speaker-recongition-models/"
        "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
    ),
    sha256="e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25",
    size=28_281_139,
    license="Apache-2.0",
)

SILERO_VAD_MODEL = ModelAsset(
    key="silero_vad",
    filename="silero_vad.onnx",
    url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
    sha256="9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
    size=643_854,
    license="MIT",
)

GTCRN_MODEL = ModelAsset(
    key="gtcrn",
    filename="gtcrn_simple.onnx",
    url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speech-enhancement-models/gtcrn_simple.onnx"
    ),
    sha256="e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534",
    size=535_638,
    license="MIT",
)

_AUDIO_TAGGER_PREFIX = "sherpa-onnx-zipformer-small-audio-tagging-2024-04-15"
AUDIO_TAGGER_MODEL = ModelAsset(
    key="audio_tagger_model",
    filename="audio_tagger/model.int8.onnx",
    url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "audio-tagging-models/"
        f"{_AUDIO_TAGGER_PREFIX}.tar.bz2"
    ),
    sha256="69304b8a1b96bbe6b7d16c24079f0732c65faf3568a14cb82a8238c709afe76c",
    size=27_038_066,
    license="Apache-2.0",
)
AUDIO_TAGGER_LABELS = ModelAsset(
    key="audio_tagger_labels",
    filename="audio_tagger/class_labels_indices.csv",
    url=AUDIO_TAGGER_MODEL.url,
    sha256="cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429",
    size=14_675,
    license="Apache-2.0",
)
AUDIO_TAGGER_ARCHIVE = ArchiveAsset(
    key="audio_tagger_archive",
    filename=".downloads/audio_tagger.tar.bz2",
    url=AUDIO_TAGGER_MODEL.url,
    sha256="07e2fafcdcbc461f2816188d9b0bbafced12584030cf67d5652e549ef256a2c6",
    size=111_034_072,
    license="Apache-2.0",
    members=(
        (f"{_AUDIO_TAGGER_PREFIX}/model.int8.onnx", AUDIO_TAGGER_MODEL),
        (f"{_AUDIO_TAGGER_PREFIX}/class_labels_indices.csv", AUDIO_TAGGER_LABELS),
    ),
)


@dataclass(frozen=True)
class ModelPaths:
    campplus: Path
    silero_vad: Path
    gtcrn: Path | None
    audio_tagger_model: Path | None
    audio_tagger_labels: Path | None

    @property
    def speaker_model_id(self) -> str:
        return "3dspeaker-campplus-zh-cn-16k-common-v1"

    @property
    def speaker_model_sha256(self) -> str:
        return CAMPPUS_MODEL.sha256


def default_models_dir() -> Path:
    if configured := os.environ.get("BVR_MODELS_DIR", "").strip():
        return Path(configured).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "bvr" / "models"
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "bvr" / "models"


def default_data_dir() -> Path:
    if configured := os.environ.get("BVR_DATA_DIR", "").strip():
        return Path(configured).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "bvr" / "data"
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "bvr"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matches(path: Path, asset: ModelAsset) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == asset.size
        and file_sha256(path) == asset.sha256
    )


class _DownloadLock:
    """Cross-process advisory lock; the lock file is removed on release."""

    def __init__(self, path: Path):
        self.path = path
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        if os.name == "nt":
            import msvcrt

            self.handle.seek(0)
            if self.handle.tell() == 0 and self.path.stat().st_size == 0:
                self.handle.write(b"\0")
                self.handle.flush()
            deadline = time.monotonic() + 300
            while True:
                try:
                    self.handle.seek(0)
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise ModelError("等待模型下载锁超时")
                    time.sleep(0.2)
        else:
            import fcntl

            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *_):
        if self.handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self.handle.seek(0)
                try:
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            else:
                import fcntl

                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        finally:
            self.handle.close()
            self.handle = None


def _download_asset(asset: ModelAsset, models_dir: Path) -> Path:
    destination = models_dir / asset.filename
    if _matches(destination, asset):
        return destination
    if destination.exists():
        destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.part")
    request = Request(asset.url, headers={"User-Agent": "bvr/0.1"})
    try:
        try:
            response_context = urlopen(request, timeout=60)
        except OSError as exc:
            raise ModelError(f"下载模型 {asset.key} 失败：{exc}") from exc
        with response_context as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if temporary.stat().st_size != asset.size:
            raise ModelChecksumError(
                f"{asset.key} 大小不符：期望 {asset.size}，实际 {temporary.stat().st_size}"
            )
        actual = file_sha256(temporary)
        if actual != asset.sha256:
            raise ModelChecksumError(
                f"{asset.key} SHA-256 不符：期望 {asset.sha256}，实际 {actual}"
            )
        os.replace(temporary, destination)
        return destination
    finally:
        temporary.unlink(missing_ok=True)


def _extract_archive(models_dir: Path) -> None:
    archive_path = models_dir / AUDIO_TAGGER_ARCHIVE.filename
    archive_asset = ModelAsset(
        key=AUDIO_TAGGER_ARCHIVE.key,
        filename=AUDIO_TAGGER_ARCHIVE.filename,
        url=AUDIO_TAGGER_ARCHIVE.url,
        sha256=AUDIO_TAGGER_ARCHIVE.sha256,
        size=AUDIO_TAGGER_ARCHIVE.size,
        license=AUDIO_TAGGER_ARCHIVE.license,
    )
    _download_asset(archive_asset, models_dir)
    wanted = dict(AUDIO_TAGGER_ARCHIVE.members)
    extracted: set[str] = set()
    with tarfile.open(archive_path, "r:bz2") as archive:
        for member in archive.getmembers():
            asset = wanted.get(member.name)
            if asset is None or not member.isfile():
                continue
            source = archive.extractfile(member)
            if source is None:
                continue
            destination = models_dir / asset.filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.name}.{os.getpid()}.part")
            try:
                with source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                if not _matches(temporary, asset):
                    raise ModelChecksumError(f"解包后的 {asset.key} 校验失败")
                os.replace(temporary, destination)
                extracted.add(member.name)
            finally:
                temporary.unlink(missing_ok=True)
    missing = set(wanted) - extracted
    if missing:
        raise ModelError(f"音效标签模型压缩包缺少文件：{', '.join(sorted(missing))}")
    archive_path.unlink(missing_ok=True)
    try:
        archive_path.parent.rmdir()
    except OSError:
        pass


def ensure_models(
    models_dir: Path | str | None = None,
    *,
    include_denoiser: bool = True,
    include_semantic: bool = True,
    download: bool = True,
) -> ModelPaths:
    """Verify local models and optionally download missing pinned assets."""
    root = (
        Path(models_dir).expanduser()
        if models_dir is not None
        else default_models_dir()
    )
    root.mkdir(parents=True, exist_ok=True)
    required = [CAMPPUS_MODEL, SILERO_VAD_MODEL]
    if include_denoiser:
        required.append(GTCRN_MODEL)
    with _DownloadLock(root / ".models.lock"):
        for asset in required:
            path = root / asset.filename
            if _matches(path, asset):
                continue
            if not download:
                if path.exists():
                    raise ModelChecksumError(
                        f"模型 {asset.key} 校验失败（{path}）；请重新运行 `bvr models download`"
                    )
                raise ModelUnavailableError(
                    f"缺少模型 {asset.key}（{path}）；请运行 `bvr models download`"
                )
            _download_asset(asset, root)
        if include_semantic:
            tagger_ok = all(
                _matches(root / asset.filename, asset)
                for _, asset in AUDIO_TAGGER_ARCHIVE.members
            )
            if not tagger_ok:
                if not download:
                    existing = [
                        root / asset.filename
                        for _, asset in AUDIO_TAGGER_ARCHIVE.members
                        if (root / asset.filename).exists()
                    ]
                    if existing:
                        raise ModelChecksumError(
                            "音效标签模型文件校验失败；请重新运行 `bvr models download`"
                        )
                    raise ModelUnavailableError(
                        "缺少音效标签模型；请运行 `bvr models download` 或关闭语义过滤"
                    )
                _extract_archive(root)

    return ModelPaths(
        campplus=root / CAMPPUS_MODEL.filename,
        silero_vad=root / SILERO_VAD_MODEL.filename,
        gtcrn=(root / GTCRN_MODEL.filename) if include_denoiser else None,
        audio_tagger_model=(root / AUDIO_TAGGER_MODEL.filename)
        if include_semantic
        else None,
        audio_tagger_labels=(root / AUDIO_TAGGER_LABELS.filename)
        if include_semantic
        else None,
    )


def model_status(models_dir: Path | str | None = None) -> list[dict]:
    root = (
        Path(models_dir).expanduser()
        if models_dir is not None
        else default_models_dir()
    )
    rows = []
    assets = [
        CAMPPUS_MODEL,
        SILERO_VAD_MODEL,
        GTCRN_MODEL,
        AUDIO_TAGGER_MODEL,
        AUDIO_TAGGER_LABELS,
    ]
    for asset in assets:
        path = root / asset.filename
        present = path.is_file()
        rows.append(
            {
                "key": asset.key,
                "path": str(path),
                "present": present,
                "valid": _matches(path, asset) if present else False,
                "size": asset.size,
                "sha256": asset.sha256,
                "license": asset.license,
                "source": asset.url,
            }
        )
    return rows
