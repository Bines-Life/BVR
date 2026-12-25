"""锁定版本的模型清单、校验和与本地安装路径喵。

所有外部权重的 URL、SHA-256、大小和 license 都集中写在这，下载前必须逐项对上；
本喵可不允许随便换个来源文件就混进来。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..errors import ModelUnavailableError


@dataclass(frozen=True)
class ModelAsset:
    """单个不可变模型文件的描述：键名、落盘相对路径、来源与校验信息喵。"""

    key: str
    filename: str
    url: str
    sha256: str
    size: int
    license: str


@dataclass(frozen=True)
class ArchiveAsset:
    """打包分发的模型压缩包描述，`members` 记录压缩包内成员名到落盘 `ModelAsset` 的映射喵。"""

    key: str
    filename: str
    url: str
    sha256: str
    size: int
    license: str
    members: tuple[tuple[str, ModelAsset], ...]


# 说话人 embedding 模型均来自 sherpa-onnx 的 speaker-recongition-models 发布页，按需启用。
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

TITANET_LARGE_MODEL = ModelAsset(
    key="titanet_large",
    filename="nemo_en_titanet_large.onnx",
    url=(
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speaker-recongition-models/nemo_en_titanet_large.onnx"
    ),
    sha256="d51abcf31717ef28162f26acb9d44dd4127c3d44c9b8624f699f3425daca8e77",
    size=101_405_493,
    license="CC-BY-4.0",
)

# 对外暴露的说话人模型标识；最后一个 `eres2net_wespeaker` 是融合方案，不是单个文件。
SPEAKER_MODEL_IDS = {
    "campplus": "3dspeaker-campplus-zh-cn-16k-common-v1",
    "eres2net_base": "3dspeaker-eres2net-base-200k-zh-cn-16k-v1",
    "wespeaker_en_r34_lm": "wespeaker-en-voxceleb-resnet34-lm-v1",
    "titanet_large": "nemo-en-titanet-large-v1",
    "eres2net_wespeaker": "bvr-eres2net-base-wespeaker-r34-lm-3to1-v1",
}


def speaker_model_components(name: str) -> tuple[str, ...]:
    """把说话人模型名解析成实际需要的权重键元组喵。

    融合模型 `eres2net_wespeaker` 需要同时加载两个子模型，其它名字原样返回单元素元组。
    """
    if name == "eres2net_wespeaker":
        return ("eres2net_base", "wespeaker_en_r34_lm")
    return (name,)


# 以下为 VAD、降噪、音效标签、说话人分段、目标提取、分离、ASR 等辅助模型清单。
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

# 音效标签模型以 tar.bz2 分发；`AUDIO_TAGGER_LABELS` 复用同一 URL，只是记录解包后的 CSV。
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

# 说话人分段（pyannote）压缩包；`_VOXLOCK_PREFIX` 下是目标说话人提取的一对模型。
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

# SepFormer 三模型盲分离的四个权重，统一从 Hugging Face 的 sepformer-libri3mix 仓库拉取。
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

# ConvTasNet 宽带分离权重，URL 里的 revision 是写死的提交哈希，别手滑改掉啦。
CONVTASNET_LIBRI2MIX = ModelAsset(
    key="convtasnet_libri2mix_16k",
    filename="convtasnet_libri2mix_16k/pytorch_model.bin",
    url=(
        "https://huggingface.co/JorisCos/ConvTasNet_Libri2Mix_sepclean_16k/resolve/"
        "e1ef95ab7a037950f3a606b9a56760cf94701d3d/pytorch_model.bin"
    ),
    sha256="8d97f012f7b2f22bb79cb0d0983a7ba27a52c1796ee3f63cbf25b4d28630adce",
    size=20_394_640,
    license="CC BY-SA (model card metadata: 4.0; license notice: 3.0)",
)

CONVTASNET_LIBRI3MIX = ModelAsset(
    key="convtasnet_libri3mix_16k",
    filename="convtasnet_libri3mix_16k/pytorch_model.bin",
    url=(
        "https://huggingface.co/JorisCos/ConvTasNet_Libri3Mix_sepclean_16k/resolve/"
        "4d2ee438cee8cc31708770028ab2332287da4f01/pytorch_model.bin"
    ),
    sha256="d6d512bf70fde36d2bcce4fc9873d823f4db278b95fee7107862141d9eaf75a9",
    size=20_658_832,
    license="CC-BY-SA-4.0",
)

# Spleeter 两轨（vocals + accompaniment）音乐分离，同样用压缩包分发。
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

# 电影感处理用的 Bandit v2 模型，以及 SenseVoice ASR 的模型与词表。
CINEMATIC_MODEL = ModelAsset(
    key="bandit-v2-multilingual",
    filename="bandit_v2/bandit-v2-fp16.bin",
    url="https://huggingface.co/ph99/bandit-v2-fp16/resolve/3abc5166ca729575cb7804af5c7c28d7588ee66f/bandit-v2-fp16.bin",
    size=57_244_688,
    sha256="d7e2e4c71ba09219d7258e384965036001d9f0a8be5ea47b2916c242f1b81063",
    license="CC-BY-SA-4.0",
)

SENSE_VOICE_REVISION = "2365baeacb507f821a0c8120fcee3d484dba7a07"
_SENSE_VOICE_URL = (
    "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    f"/resolve/{SENSE_VOICE_REVISION}"
)
SENSE_VOICE_MODEL = ModelAsset(
    key="sense_voice_small_int8",
    filename="sensevoice/model.int8.onnx",
    url=f"{_SENSE_VOICE_URL}/model.int8.onnx",
    sha256="c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
    size=239_233_841,
    license="FunASR Model License",
)
SENSE_VOICE_TOKENS = ModelAsset(
    key="sense_voice_tokens",
    filename="sensevoice/tokens.txt",
    url=f"{_SENSE_VOICE_URL}/tokens.txt",
    sha256="f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
    size=315_894,
    license="FunASR Model License",
)
# 单独的 ASR 资产集合。流式转写用 AudioSet 音效标签器判断纯背景/纯音乐，
# 所以把标签模型也放进 `--asr-only`；`ASR_CORE_ASSETS` 是离线转写必需的最小集合。
ASR_CORE_ASSETS = (SENSE_VOICE_MODEL, SENSE_VOICE_TOKENS, SILERO_VAD_MODEL)
ASR_ASSETS = (
    *ASR_CORE_ASSETS,
    AUDIO_TAGGER_MODEL,
    AUDIO_TAGGER_LABELS,
)

MODEL_ASSETS = (
    SENSE_VOICE_MODEL,
    SENSE_VOICE_TOKENS,
    CINEMATIC_MODEL,
    CAMPPUS_MODEL,
    ERES2NET_BASE_MODEL,
    WESPEAKER_EN_R34_LM_MODEL,
    TITANET_LARGE_MODEL,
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
    CONVTASNET_LIBRI2MIX,
    CONVTASNET_LIBRI3MIX,
    SPLEETER_VOCALS_MODEL,
    SPLEETER_ACCOMPANIMENT_MODEL,
)


@dataclass(frozen=True)
class ModelPaths:
    """一次解析得到的本地模型路径集合喵。

    必填的只有 `campplus` 与 `silero_vad`，其余可选模型未启用时对应字段为 `None`。
    """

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
    convtasnet_libri3mix_16k: Path | None = None
    convtasnet_libri2mix_16k: Path | None = None
    cinematic: Path | None = None
    titanet_large: Path | None = None

    @property
    def speaker_model_id(self) -> str:
        """默认说话人模型的版本标识，固定指向 CAM++ zh-cn 16k 喵。"""
        return "3dspeaker-campplus-zh-cn-16k-common-v1"

    @property
    def speaker_model_sha256(self) -> str:
        """默认说话人模型（CAM++）的期望 SHA-256。"""
        return CAMPPUS_MODEL.sha256

    def speaker_model(self, name: str) -> tuple[Path, str, str]:
        """按名字取 `(权重路径, 模型标识, 期望 SHA-256)` 三元组喵。

        可选模型未启用时抛 `ModelUnavailableError`，名字不认识则抛 `ValueError`。
        """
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
        if name == "titanet_large":
            if self.titanet_large is None:
                raise ModelUnavailableError("TitaNet-Large 模型未启用或未安装")
            return (
                self.titanet_large,
                SPEAKER_MODEL_IDS[name],
                TITANET_LARGE_MODEL.sha256,
            )
        raise ValueError(f"未知说话人模型：{name}")
