"""Offline verification and synchronized model installation."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

from ..errors import ModelChecksumError, ModelUnavailableError
from .manifest import (
    ASR_ASSETS,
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


def _ensure_file(asset: ModelAsset, root: Path, download: bool, command: str) -> None:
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


def ensure_asr_models(
    models_dir: Path | str | None = None, *, download: bool = True
) -> Path:
    """Verify the standalone ASR assets and return their cache root."""
    root = (
        Path(models_dir).expanduser()
        if models_dir is not None
        else default_models_dir()
    )
    lock = _DownloadLock(root / ".models.lock") if download else nullcontext()
    with lock:
        for asset in ASR_ASSETS:
            _ensure_file(asset, root, download, "bvr models download --asr-only")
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
    """Verify local models and optionally download missing pinned assets."""
    root = (
        Path(models_dir).expanduser()
        if models_dir is not None
        else default_models_dir()
    )
    root.mkdir(parents=True, exist_ok=True)
    required = [CAMPPUS_MODEL, SILERO_VAD_MODEL]
    if include_eres2net:
        required.append(ERES2NET_BASE_MODEL)
    if include_wespeaker_en:
        required.append(WESPEAKER_EN_R34_LM_MODEL)
    if include_titanet:
        required.append(TITANET_LARGE_MODEL)
    if include_blind_separation:
        required.extend(
            (
                SEPFORMER_HYPERPARAMS,
                SEPFORMER_ENCODER,
                SEPFORMER_DECODER,
                SEPFORMER_MASKNET,
            )
        )
    if include_cinematic:
        required.append(CINEMATIC_MODEL)
    if include_wideband:
        required.extend((CONVTASNET_LIBRI3MIX, CONVTASNET_LIBRI2MIX))
    if include_denoiser:
        required.append(GTCRN_MODEL)
    with _DownloadLock(root / ".models.lock"):
        for asset in required:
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
    """Do not require new weights to process an input with an older offline cache."""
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
    root = (
        Path(models_dir).expanduser()
        if models_dir is not None
        else default_models_dir()
    )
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
