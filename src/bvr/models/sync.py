"""离线校验与同步安装模型喵。

这里负责按需检查本地缓存是否齐全、可选地补下载缺失的锁定版本资产，
并把解析好的路径打包成 `ModelPaths` 交给上层；杂鱼只管调 `ensure_models` 就好啦。
"""

from __future__ import annotations

import stat
from contextlib import nullcontext
from pathlib import Path

from .._options import boolean
from .._paths import io_path, raw_path, resolve_directory
from ..errors import ModelChecksumError, ModelError, ModelUnavailableError
from .manifest import (
    ASR_CORE_ASSETS,
    AUDIO_TAGGER_ARCHIVE,
    AUDIO_TAGGER_LABELS,
    AUDIO_TAGGER_MODEL,
    CAMPPUS_MODEL,
    CINEMATIC_MODEL,
    CONVTASNET_LIBRI2MIX,
    CONVTASNET_LIBRI3MIX,
    ERES2NET_BASE_MODEL,
    GTCRN_MODEL,
    MODEL_ASSETS,
    PYANNOTE_SEGMENTATION_ARCHIVE,
    PYANNOTE_SEGMENTATION_MODEL,
    SEPFORMER_DECODER,
    SEPFORMER_ENCODER,
    SEPFORMER_HYPERPARAMS,
    SEPFORMER_MASKNET,
    SILERO_VAD_MODEL,
    SPLEETER_ACCOMPANIMENT_MODEL,
    SPLEETER_ARCHIVE,
    SPLEETER_VOCALS_MODEL,
    TITANET_LARGE_MODEL,
    VOXLOCK_ARCHIVE,
    VOXLOCK_CHUNK_MODEL,
    VOXLOCK_ENROLL_MODEL,
    WESPEAKER_EN_R34_LM_MODEL,
    ModelAsset,
    ModelPaths,
)
from .storage import (
    _download_asset,
    _DownloadLock,
    _ensure_archive,
    _matches,
    default_models_dir,
)

_SEPFORMER_FILES = (
    SEPFORMER_HYPERPARAMS,
    SEPFORMER_ENCODER,
    SEPFORMER_DECODER,
    SEPFORMER_MASKNET,
)


def sepformer_uninstalled(root: Path) -> bool:
    """只识别完全未安装的可选套件，半套和异常文件交给严格校验。"""
    directory = (root / SEPFORMER_HYPERPARAMS.filename).parent
    try:
        try:
            directory.lstat()
        except FileNotFoundError:
            return True
        # 目录链接允许指向只读缓存，断链和不可访问的目录不能当成未安装。
        # Win32 访问普通文件下的子项时也可能报 FileNotFoundError。
        if not stat.S_ISDIR(directory.stat().st_mode):
            raise NotADirectoryError(directory)
        for asset in _SEPFORMER_FILES:
            try:
                (root / asset.filename).lstat()
            except FileNotFoundError:
                continue
            return False
    except OSError as exc:
        raise ModelError(f"无法检查 SepFormer 模型目录 {directory}：{exc}") from exc
    return True


def _ensure_file(asset: ModelAsset, root: Path, download: bool, command: str) -> None:
    """确保单个模型文件存在且校验通过喵。

    校验不过时区分两种情况：`download=False` 抛 `ModelChecksumError` 或
    `ModelUnavailableError` 并附上修复命令；`download=True` 则直接重新下载。
    """
    path = root / asset.filename
    if _matches(path, asset):
        return
    if not download:
        if path.exists():
            raise ModelChecksumError(
                f"模型 {asset.key} 校验失败（{path}）；请重新运行 `{command}`"
            )
        raise ModelUnavailableError(
            f"缺少模型 {asset.key}（{path}）；请运行 `{command}`"
        )
    _download_asset(asset, root)


def verify_stream_vad(root: Path) -> None:
    """每个流都要从磁盘新建检测器，只复验它实际读取的权重。"""
    try:
        _ensure_file(SILERO_VAD_MODEL, root, False, "bvr models download --asr-only")
    except OSError as exc:
        raise ModelError(f"无法读取 Silero VAD 模型：{exc}") from exc


def stream_semantic_files(root: Path) -> tuple[Path, Path] | None:
    """只读校验流式语义资产。旧版纯 ASR 缓存允许完全不安装标签器。"""
    try:
        _ensure_archive(
            root, AUDIO_TAGGER_ARCHIVE, download=False, display_name="流式语义门控模型"
        )
    except ModelUnavailableError:
        return None
    return root / AUDIO_TAGGER_MODEL.filename, root / AUDIO_TAGGER_LABELS.filename


def _model_root(models_dir: Path | str | None) -> Path:
    """按文件系统解释 ..，普通相对目录仍按原样返回给命令行和调用方。"""
    try:
        root = (
            default_models_dir()
            if models_dir is None
            else raw_path(models_dir).expanduser()
        )
        root = io_path(root)
        # 取锁会递归建目录。先确认已有前缀都能实际穿过，避免创建 missing/..，
        # 只允许普通末级目录缺失。保留 root 本身，兼容相对路径的显示约定。
        resolve_directory(root)
        return root
    except (OSError, RuntimeError, ValueError) as exc:
        raise ModelError(f"无法解析模型目录：{exc}") from exc


def ensure_asr_models(
    models_dir: Path | str | None = None,
    *,
    download: bool = True,
    include_semantic: bool = True,
) -> Path:
    """校验独立 ASR 资产并返回它们的缓存根目录喵。

    `models_dir` 为空时用 `default_models_dir()`；`download=True` 时全程持有下载锁。
    必装 `ASR_CORE_ASSETS`（SenseVoice 模型、词表与 VAD）。默认还会安装 AudioSet
    音效标签器，供流式转写识别纯背景/纯音乐；`include_semantic=False` 可跳过它。
    """
    download = boolean(download, "download")
    include_semantic = boolean(include_semantic, "include_semantic")
    root = _model_root(models_dir)
    # 不下载就不需要加锁，用 `nullcontext` 占位保持分支结构一致。
    lock = _DownloadLock(root / ".models.lock") if download else nullcontext()
    with lock:
        for asset in ASR_CORE_ASSETS:
            _ensure_file(asset, root, download, "bvr models download --asr-only")
        if include_semantic:
            _ensure_archive(
                root,
                AUDIO_TAGGER_ARCHIVE,
                download=download,
                display_name="流式语义门控模型",
            )
    return root


def ensure_models(
    models_dir: Path | str | None = None,
    *,
    include_denoiser: bool = True,
    include_semantic: bool = True,
    include_diarization: bool = False,
    include_target_extraction: bool = False,
    include_blind_separation: bool = False,
    include_wideband: bool = False,
    include_cinematic: bool = False,
    include_music_separation: bool = False,
    include_eres2net: bool = False,
    include_wespeaker_en: bool = False,
    include_titanet: bool = False,
    download: bool = True,
) -> ModelPaths:
    """校验本地模型，并按需下载缺失的锁定资产喵。

    返回 `ModelPaths`。必选资产是 CAM++ 与 Silero VAD；其余按开关启用：
    `include_eres2net`/`include_wespeaker_en`/`include_titanet` 选说话人模型，
    `include_blind_separation` 对应 SepFormer 盲分离，`include_cinematic` 对应 Bandit v2，
    `include_wideband` 对应 ConvTasNet，`include_denoiser` 对应 GTCRN；
    `include_semantic`（音效标签）、`include_diarization`（pyannote 分段）、
    `include_target_extraction`（VoxLock）、`include_music_separation`（Spleeter）
    以压缩包形式安装。`download=False` 时只读校验，不创建目录或下载锁。
    """
    download = boolean(download, "download")
    include_denoiser = boolean(include_denoiser, "include_denoiser")
    include_semantic = boolean(include_semantic, "include_semantic")
    include_diarization = boolean(include_diarization, "include_diarization")
    include_target_extraction = boolean(
        include_target_extraction, "include_target_extraction"
    )
    include_blind_separation = boolean(
        include_blind_separation, "include_blind_separation"
    )
    include_wideband = boolean(include_wideband, "include_wideband")
    include_cinematic = boolean(include_cinematic, "include_cinematic")
    include_music_separation = boolean(
        include_music_separation, "include_music_separation"
    )
    include_eres2net = boolean(include_eres2net, "include_eres2net")
    include_wespeaker_en = boolean(include_wespeaker_en, "include_wespeaker_en")
    include_titanet = boolean(include_titanet, "include_titanet")
    root = _model_root(models_dir)
    # 必选的两个模型：说话人 embedding 与 VAD，缺了核心流程直接跑不起来。
    required = [CAMPPUS_MODEL, SILERO_VAD_MODEL]
    if include_eres2net:
        required.append(ERES2NET_BASE_MODEL)
    if include_wespeaker_en:
        required.append(WESPEAKER_EN_R34_LM_MODEL)
    if include_titanet:
        required.append(TITANET_LARGE_MODEL)
    if include_blind_separation:
        required.extend(_SEPFORMER_FILES)
    if include_cinematic:
        required.append(CINEMATIC_MODEL)
    if include_wideband:
        required.extend((CONVTASNET_LIBRI3MIX, CONVTASNET_LIBRI2MIX))
    if include_denoiser:
        required.append(GTCRN_MODEL)
    lock = _DownloadLock(root / ".models.lock") if download else nullcontext()
    with lock:
        for asset in required:
            # 电影感人声模型有专属开关，提示命令时要带上 `--cinematic-vocals`。
            command = "bvr models download" + (
                " --cinematic-vocals" if asset == CINEMATIC_MODEL else ""
            )
            _ensure_file(asset, root, download, command)
        if include_semantic:
            _ensure_archive(
                root,
                AUDIO_TAGGER_ARCHIVE,
                download=download,
                display_name="音效标签模型",
            )
        if include_diarization:
            _ensure_archive(
                root,
                PYANNOTE_SEGMENTATION_ARCHIVE,
                download=download,
                display_name="说话人分段模型",
            )
        if include_target_extraction:
            _ensure_archive(
                root,
                VOXLOCK_ARCHIVE,
                download=download,
                display_name="目标说话人提取模型",
            )
        if include_music_separation:
            _ensure_archive(
                root,
                SPLEETER_ARCHIVE,
                download=download,
                display_name="音乐分离模型",
            )

    # 未启用的模型对应字段一律填 `None`，`sepformer_libri3mix` 指向整个权重目录而不是单个文件。
    return ModelPaths(
        cinematic=(root / CINEMATIC_MODEL.filename) if include_cinematic else None,
        convtasnet_libri2mix_16k=(root / CONVTASNET_LIBRI2MIX.filename)
        if include_wideband
        else None,
        convtasnet_libri3mix_16k=(root / CONVTASNET_LIBRI3MIX.filename)
        if include_wideband
        else None,
        campplus=root / CAMPPUS_MODEL.filename,
        silero_vad=root / SILERO_VAD_MODEL.filename,
        gtcrn=(root / GTCRN_MODEL.filename) if include_denoiser else None,
        audio_tagger_model=(root / AUDIO_TAGGER_MODEL.filename)
        if include_semantic
        else None,
        audio_tagger_labels=(root / AUDIO_TAGGER_LABELS.filename)
        if include_semantic
        else None,
        pyannote_segmentation=(root / PYANNOTE_SEGMENTATION_MODEL.filename)
        if include_diarization
        else None,
        voxlock_enroll=(root / VOXLOCK_ENROLL_MODEL.filename)
        if include_target_extraction
        else None,
        voxlock_chunk=(root / VOXLOCK_CHUNK_MODEL.filename)
        if include_target_extraction
        else None,
        spleeter_vocals=(root / SPLEETER_VOCALS_MODEL.filename)
        if include_music_separation
        else None,
        spleeter_accompaniment=(root / SPLEETER_ACCOMPANIMENT_MODEL.filename)
        if include_music_separation
        else None,
        eres2net_base=(root / ERES2NET_BASE_MODEL.filename)
        if include_eres2net
        else None,
        wespeaker_en_r34_lm=(root / WESPEAKER_EN_R34_LM_MODEL.filename)
        if include_wespeaker_en
        else None,
        titanet_large=(root / TITANET_LARGE_MODEL.filename)
        if include_titanet
        else None,
        sepformer_libri3mix=(root / "sepformer_libri3mix")
        if include_blind_separation
        else None,
    )


def wideband_checkpoint(
    root: Path, *, download: bool, asset: ModelAsset = CONVTASNET_LIBRI3MIX
) -> Path | None:
    """取宽带分离权重路径，本地已有就直接用，不再强求新权重喵。

    校验通过返回路径；`download=False` 时缺了就返回 `None`，等于告诉调用方
    “旧的离线缓存也能凑合用”；`download=True` 时才加锁补齐。
    """
    download = boolean(download, "download")
    path = root / asset.filename
    if _matches(path, asset):
        return path
    if not download:
        return None
    with _DownloadLock(root / ".models.lock"):
        return _download_asset(asset, root)


def model_status(
    models_dir: Path | str | None = None,
    *,
    assets: tuple[ModelAsset, ...] = MODEL_ASSETS,
) -> list[dict]:
    """列出每个模型资产的本地状态，返回可直接序列化的字典列表喵。

    每行含 `key`、`path`、`present`、`valid`、`size`、`sha256`、`license`、`source`；
    文件不存在时 `valid` 恒为 `False`，不会去算哈希。
    """
    root = _model_root(models_dir)
    rows = []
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
