"""模型路径约定、校验和、下载与压缩包解包喵。

下载一律先写临时 `.part` 文件、过大小和 SHA-256 双重校验后再 `os.replace` 原子落盘，
杂鱼别想拿半截文件糊弄本喵。
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tarfile
import time
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.request import Request, urlopen

from .._paths import resolve_directory
from ..errors import ModelChecksumError, ModelError, ModelUnavailableError
from .manifest import ArchiveAsset, ModelAsset

if TYPE_CHECKING:
    from typing import Protocol

    class _FileIdentity(Protocol):
        @property
        def key(self) -> str: ...

        @property
        def size(self) -> int: ...

        @property
        def sha256(self) -> str: ...


def default_models_dir() -> Path:
    """返回模型缓存根目录喵。

    优先读环境变量 `BVR_MODELS_DIR`；Windows 用 `%LOCALAPPDATA%\\bvr\\models`，
    其它平台用 `$XDG_CACHE_HOME/bvr/models`。
    """
    if configured := os.environ.get("BVR_MODELS_DIR", "").strip():
        return Path(configured).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "bvr" / "models"
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "bvr" / "models"


def resolve_models_dir(models_dir: Path | str | None) -> Path:
    """在实例初始化时固定缓存根目录，避免延迟加载受宿主切换工作目录影响。"""
    try:
        root = (
            default_models_dir()
            if models_dir is None
            else Path(models_dir).expanduser()
        )
        return resolve_directory(root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ModelError(f"无法解析模型目录：{exc}") from exc


def default_data_dir() -> Path:
    """返回用户数据目录喵。

    优先读 `BVR_DATA_DIR`；Windows 落在 `%LOCALAPPDATA%\\bvr\\data`，
    其它平台按 XDG 规范落在 `$XDG_DATA_HOME/bvr`。
    """
    if configured := os.environ.get("BVR_DATA_DIR", "").strip():
        return Path(configured).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "bvr" / "data"
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "bvr"


def _verified_bytes(path: Path, asset: _FileIdentity) -> bytes:
    """只读一次固定大小的本地文件，加载器直接使用已校验的同一份字节。"""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        state = os.fstat(fd)
        if not stat.S_ISREG(state.st_mode) or state.st_size != asset.size:
            raise ModelError(f"{asset.key} 模型大小或类型异常")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(asset.size + 1)
    finally:
        os.close(fd)
    if len(data) != asset.size or hashlib.sha256(data).hexdigest() != asset.sha256:
        raise ModelError(f"{asset.key} 模型校验失败")
    return data


def file_sha256(path: Path) -> str:
    """按 1 MiB 分块计算文件 SHA-256，返回十六进制小写串喵；大模型也不会一口吃爆内存。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matches(path: Path, asset: ModelAsset) -> bool:
    """判断本地文件是否与清单一致：先比大小省一次哈希，再比 SHA-256 喵。"""
    try:
        return (
            path.is_file()
            and path.stat().st_size == asset.size
            and file_sha256(path) == asset.sha256
        )
    except FileNotFoundError:
        # 只读校验不持下载锁，另一个进程可能刚好移除了待修复的文件。
        return False


class _DownloadLock:
    """跨进程的建议性文件锁；锁文件在各版本间复用，不随下载删除喵。"""

    def __init__(self, path: Path):
        """记下锁文件路径，句柄等进入上下文时再打开。"""
        self.path = path
        self.handle = None

    def __enter__(self):
        """获取独占锁并返回自身；Windows 下最多等 300 秒，超时抛 `ModelError` 喵。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        if os.name == "nt":
            import msvcrt

            # Windows 的 `msvcrt.locking` 按字节加锁，空文件必须先写一个字节占位。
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
        """释放锁并关闭句柄；解锁失败也别把 close 漏掉喵。"""
        if self.handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self.handle.seek(0)
                # 解锁失败无所谓，进程退出时系统也会收走文件锁。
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
    """下载单个模型资产并返回落盘路径喵。

    已存在且校验通过直接复用；否则先下到带 PID 的临时文件，校验大小与 SHA-256 后原子替换。
    任何异常都会在 `finally` 里清掉临时文件，并转成 `ModelError`/`ModelChecksumError`。
    """
    destination = models_dir / asset.filename
    if _matches(destination, asset):
        return destination
    # 旧文件校验不过就先删掉，免得残留坏文件误导后续判断。
    if destination.exists():
        destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    # 临时名带 PID，避免并发进程互相覆盖对方下到一半的文件。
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
    """把 `ArchiveAsset` 投影成同样字段的 `ModelAsset`，好复用单文件下载逻辑喵。"""
    return ModelAsset(
        key=archive.key,
        filename=archive.filename,
        url=archive.url,
        sha256=archive.sha256,
        size=archive.size,
        license=archive.license,
    )


def _extract_archive(models_dir: Path, spec: ArchiveAsset) -> None:
    """下载并解包压缩包，只挑 `spec.members` 里列出的成员，逐个校验后原子落盘喵。

    缺少任一成员会抛 `ModelError`；全部完成后删掉压缩包并尝试清理 `.downloads` 空目录。
    """
    archive_path = models_dir / spec.filename
    _download_asset(_archive_model_asset(spec), models_dir)
    wanted = dict(spec.members)
    extracted: set[str] = set()
    with tarfile.open(archive_path, "r:bz2") as archive:
        for member in archive.getmembers():
            # 只解压清单点名的普通文件，其它成员一律跳过，防止路径穿越或夹带私货。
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
    # 清单里有、解包后却没有的成员，说明压缩包本身不对，直接报错不商量。
    if missing:
        raise ModelError(f"{spec.key} 压缩包缺少文件：{', '.join(sorted(missing))}")
    archive_path.unlink(missing_ok=True)
    # `.downloads` 里可能还有别的压缩包，删不掉空目录就算了。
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
    """确保压缩包里的成员都已正确安装喵。

    全部校验通过就直接返回；`download=False` 时按文件是否存在区分“校验失败”和“缺失”，
    分别抛 `ModelChecksumError` / `ModelUnavailableError`，否则静默解包。
    """
    if all(_matches(root / asset.filename, asset) for _, asset in spec.members):
        return
    if not download:
        # 只有残留文件却校验不过，才提示“校验失败”，免得让用户以为文件下全了。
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
