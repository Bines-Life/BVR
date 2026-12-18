"""Model path conventions, checksums, downloads, and archive extraction."""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

from ..errors import ModelChecksumError, ModelError, ModelUnavailableError
from .manifest import ArchiveAsset, ModelAsset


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
    """Cross-process advisory lock; the lock file is reused across releases."""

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


def _archive_model_asset(archive: ArchiveAsset) -> ModelAsset:
    return ModelAsset(
        key=archive.key,
        filename=archive.filename,
        url=archive.url,
        sha256=archive.sha256,
        size=archive.size,
        license=archive.license,
    )


def _extract_archive(models_dir: Path, spec: ArchiveAsset) -> None:
    archive_path = models_dir / spec.filename
    _download_asset(_archive_model_asset(spec), models_dir)
    wanted = dict(spec.members)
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
        raise ModelError(f"{spec.key} 压缩包缺少文件：{', '.join(sorted(missing))}")
    archive_path.unlink(missing_ok=True)
    try:
        archive_path.parent.rmdir()
    except OSError:
        pass


def _ensure_archive(
    root: Path,
    spec: ArchiveAsset,
    *,
    download: bool,
    display_name: str,
) -> None:
    if all(_matches(root / asset.filename, asset) for _, asset in spec.members):
        return
    if not download:
        existing = [
            root / asset.filename
            for _, asset in spec.members
            if (root / asset.filename).exists()
        ]
        if existing:
            raise ModelChecksumError(
                f"{display_name} 文件校验失败；请重新运行 `bvr models download`"
            )
        raise ModelUnavailableError(f"缺少{display_name}；请运行 `bvr models download`")
    _extract_archive(root, spec)
