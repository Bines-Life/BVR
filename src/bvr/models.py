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

ERES2NET_BASE_MODEL = ModelAsset(
    key="eres2net_base",
    filename="eres2net_base_200k_zh-cn_16k.onnx",
    url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speaker-recongition-models/"
        "3dspeaker_speech_eres2net_base_200k_sv_zh-cn_16k-common.onnx"
    ),
    sha256="78d4730ad5a6dc1ed86914e2d76c796c6bfc6852f558dd1cbb9b16abd3c3f672",
    size=39_593_766,
    license="Apache-2.0",
)

WESPEAKER_EN_R34_LM_MODEL = ModelAsset(
    key="wespeaker_en_r34_lm",
    filename="wespeaker_en_voxceleb_resnet34_LM.onnx",
    url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speaker-recongition-models/"
        "wespeaker_en_voxceleb_resnet34_LM.onnx"
    ),
    sha256="ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b",
    size=26_530_589,
    license="Apache-2.0",
)

SPEAKER_MODEL_IDS = {
    "campplus": "3dspeaker-campplus-zh-cn-16k-common-v1",
    "eres2net_base": "3dspeaker-eres2net-base-200k-zh-cn-16k-v1",
    "wespeaker_en_r34_lm": "wespeaker-en-voxceleb-resnet34-lm-v1",
}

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

_PYANNOTE_PREFIX = "sherpa-onnx-pyannote-segmentation-3-0"
PYANNOTE_SEGMENTATION_MODEL = ModelAsset(
    key="pyannote_segmentation",
    filename="diarization/pyannote_segmentation_3_0.onnx",
    url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speaker-segmentation-models/"
        f"{_PYANNOTE_PREFIX}.tar.bz2"
    ),
    sha256="220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
    size=5_992_913,
    license="MIT",
)
PYANNOTE_SEGMENTATION_ARCHIVE = ArchiveAsset(
    key="pyannote_segmentation_archive",
    filename=".downloads/pyannote_segmentation.tar.bz2",
    url=PYANNOTE_SEGMENTATION_MODEL.url,
    sha256="24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
    size=6_958_444,
    license="MIT",
    members=((f"{_PYANNOTE_PREFIX}/model.onnx", PYANNOTE_SEGMENTATION_MODEL),),
)

_VOXLOCK_PREFIX = "sherpa-onnx-voxlock-int8"
VOXLOCK_ENROLL_MODEL = ModelAsset(
    key="voxlock_enroll",
    filename="voxlock/enroll.onnx",
    url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speech-enhancement-models/"
        f"{_VOXLOCK_PREFIX}.tar.bz2"
    ),
    sha256="5d06048c156bb8cd422d29848e6d38fb26a7b39f6f7fd92eccf2a6ed1ce003c6",
    size=12_476_014,
    license="Apache-2.0",
)
VOXLOCK_CHUNK_MODEL = ModelAsset(
    key="voxlock_chunk",
    filename="voxlock/chunk_int8.onnx",
    url=VOXLOCK_ENROLL_MODEL.url,
    sha256="df61a9d0062b0adbcf1182302b1eb8b815f15ac47ea4923e8e164c1aff64121d",
    size=66_608_910,
    license="Apache-2.0",
)
VOXLOCK_ARCHIVE = ArchiveAsset(
    key="voxlock_archive",
    filename=".downloads/voxlock_int8.tar.bz2",
    url=VOXLOCK_ENROLL_MODEL.url,
    sha256="bcb947f9e8676d3e963f6048b0088505c84f0843bfdc88cb26dde3264d81570b",
    size=72_508_647,
    license="Apache-2.0",
    members=(
        (f"{_VOXLOCK_PREFIX}/enroll.onnx", VOXLOCK_ENROLL_MODEL),
        (f"{_VOXLOCK_PREFIX}/chunk_int8.onnx", VOXLOCK_CHUNK_MODEL),
    ),
)

_SEPFORMER_BASE_URL = (
    "https://huggingface.co/speechbrain/sepformer-libri3mix/resolve/main"
)
SEPFORMER_HYPERPARAMS = ModelAsset(
    key="sepformer_libri3mix_hyperparams",
    filename="sepformer_libri3mix/hyperparams.yaml",
    url=f"{_SEPFORMER_BASE_URL}/hyperparams.yaml",
    sha256="4f0ae05600c66d7f8cf1269f54fd32dad576d4d473ad7169ef6ab26190658233",
    size=1_473,
    license="Apache-2.0",
)
SEPFORMER_ENCODER = ModelAsset(
    key="sepformer_libri3mix_encoder",
    filename="sepformer_libri3mix/encoder.ckpt",
    url=f"{_SEPFORMER_BASE_URL}/encoder.ckpt",
    sha256="e949e80c1a96965b723460209bb155eac1fdb2f6d2cf4e7b3e1d3152716f38d0",
    size=17_272,
    license="Apache-2.0",
)
SEPFORMER_DECODER = ModelAsset(
    key="sepformer_libri3mix_decoder",
    filename="sepformer_libri3mix/decoder.ckpt",
    url=f"{_SEPFORMER_BASE_URL}/decoder.ckpt",
    sha256="9afdda4e4ecb9eefb5d49329193c7a9215ae7443aab206f2fe4eb0f50988ca53",
    size=17_272,
    license="Apache-2.0",
)
SEPFORMER_MASKNET = ModelAsset(
    key="sepformer_libri3mix_masknet",
    filename="sepformer_libri3mix/masknet.ckpt",
    url=f"{_SEPFORMER_BASE_URL}/masknet.ckpt",
    sha256="416af7b09d912c486261dd824788dd92d3b21373c8ec4d029209792522f4dbcb",
    size=113_375_814,
    license="Apache-2.0",
)

_SPLEETER_PREFIX = "sherpa-onnx-spleeter-2stems-int8"
SPLEETER_VOCALS_MODEL = ModelAsset(
    key="spleeter_vocals",
    filename="spleeter/vocals.int8.onnx",
    url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "source-separation-models/"
        f"{_SPLEETER_PREFIX}.tar.bz2"
    ),
    sha256="6e9721864c0c1a6d86eaae92de71637b2daeb3df769c9c536053b46be8dd10aa",
    size=26_238_864,
    license="MIT",
)
SPLEETER_ACCOMPANIMENT_MODEL = ModelAsset(
    key="spleeter_accompaniment",
    filename="spleeter/accompaniment.int8.onnx",
    url=SPLEETER_VOCALS_MODEL.url,
    sha256="53a96a0d1520b45b8f3cc53262e3725defb686fc3a17490932f050721f4583f1",
    size=26_238_869,
    license="MIT",
)
SPLEETER_ARCHIVE = ArchiveAsset(
    key="spleeter_archive",
    filename=".downloads/spleeter_2stems_int8.tar.bz2",
    url=SPLEETER_VOCALS_MODEL.url,
    sha256="c5dc8edfa08cc9a6d82670fcca15cfe671e446385e1a28c9da8c1816d238ea17",
    size=48_623_481,
    license="MIT",
    members=(
        (f"{_SPLEETER_PREFIX}/vocals.int8.onnx", SPLEETER_VOCALS_MODEL),
        (f"{_SPLEETER_PREFIX}/accompaniment.int8.onnx", SPLEETER_ACCOMPANIMENT_MODEL),
    ),
)

MODEL_ASSETS = (
    CAMPPUS_MODEL,
    ERES2NET_BASE_MODEL,
    WESPEAKER_EN_R34_LM_MODEL,
    SILERO_VAD_MODEL,
    GTCRN_MODEL,
    AUDIO_TAGGER_MODEL,
    AUDIO_TAGGER_LABELS,
    PYANNOTE_SEGMENTATION_MODEL,
    VOXLOCK_ENROLL_MODEL,
    VOXLOCK_CHUNK_MODEL,
    SEPFORMER_HYPERPARAMS,
    SEPFORMER_ENCODER,
    SEPFORMER_DECODER,
    SEPFORMER_MASKNET,
    SPLEETER_VOCALS_MODEL,
    SPLEETER_ACCOMPANIMENT_MODEL,
)


@dataclass(frozen=True)
class ModelPaths:
    campplus: Path
    silero_vad: Path
    gtcrn: Path | None
    audio_tagger_model: Path | None
    audio_tagger_labels: Path | None
    pyannote_segmentation: Path | None = None
    voxlock_enroll: Path | None = None
    voxlock_chunk: Path | None = None
    spleeter_vocals: Path | None = None
    spleeter_accompaniment: Path | None = None
    eres2net_base: Path | None = None
    wespeaker_en_r34_lm: Path | None = None
    sepformer_libri3mix: Path | None = None

    @property
    def speaker_model_id(self) -> str:
        return "3dspeaker-campplus-zh-cn-16k-common-v1"

    @property
    def speaker_model_sha256(self) -> str:
        return CAMPPUS_MODEL.sha256

    def speaker_model(self, name: str) -> tuple[Path, str, str]:
        if name == "campplus":
            return self.campplus, SPEAKER_MODEL_IDS[name], CAMPPUS_MODEL.sha256
        if name == "eres2net_base":
            if self.eres2net_base is None:
                raise ModelUnavailableError("ERes2Net-Base 模型未启用或未安装")
            return (
                self.eres2net_base,
                SPEAKER_MODEL_IDS[name],
                ERES2NET_BASE_MODEL.sha256,
            )
        if name == "wespeaker_en_r34_lm":
            if self.wespeaker_en_r34_lm is None:
                raise ModelUnavailableError(
                    "WeSpeaker 英文 ResNet34-LM 模型未启用或未安装"
                )
            return (
                self.wespeaker_en_r34_lm,
                SPEAKER_MODEL_IDS[name],
                WESPEAKER_EN_R34_LM_MODEL.sha256,
            )
        raise ValueError(f"未知说话人模型：{name}")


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


def ensure_models(
    models_dir: Path | str | None = None,
    *,
    include_denoiser: bool = True,
    include_semantic: bool = True,
    include_diarization: bool = False,
    include_target_extraction: bool = False,
    include_blind_separation: bool = False,
    include_music_separation: bool = False,
    include_eres2net: bool = False,
    include_wespeaker_en: bool = False,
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
    if include_blind_separation:
        required.extend(
            (
                SEPFORMER_HYPERPARAMS,
                SEPFORMER_ENCODER,
                SEPFORMER_DECODER,
                SEPFORMER_MASKNET,
            )
        )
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
        sepformer_libri3mix=(root / "sepformer_libri3mix")
        if include_blind_separation
        else None,
    )


def model_status(models_dir: Path | str | None = None) -> list[dict]:
    root = (
        Path(models_dir).expanduser()
        if models_dir is not None
        else default_models_dir()
    )
    rows = []
    for asset in MODEL_ASSETS:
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
