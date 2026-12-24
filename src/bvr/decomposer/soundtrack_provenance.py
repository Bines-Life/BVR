"""记录导出 tracks 上本地对话/歌曲迁移所动用的模型喵。"""

from .soundtrack_completion import ORIGIN as COMPLETED
from .soundtrack_faint import ORIGIN as FAINT
from .soundtrack_interjection import ORIGIN as INTERJECTION
from .soundtrack_returned_copy import ORIGIN as COPY
from .soundtrack_sung_component import ORIGIN as COMPONENT
from .soundtrack_words import ORIGIN as WORD


def transfer_models(origins, config):
    """根据 candidate 的 `origins` 标签汇总应记入的模型名，按首次出现顺序去重返回。"""
    origins = set(origins)
    models = []
    # 任何走本地角色迁移/补全/词恢复的 track，都动用了两个 ConvTasNet 分离器。
    if origins.intersection(
        {
            COMPONENT,
            COMPLETED,
            WORD,
            COPY,
            INTERJECTION,
            FAINT,
            "soundtrack:paired_roles",
            "soundtrack:role_consensus",
            "soundtrack:verified_repeat",
        }
    ):
        models.extend(("convtasnet-libri2mix-16k", "convtasnet-libri3mix-16k"))
    # 经过 repeat 校验或角色共识的结果额外依赖 SepFormer 三说话人模型。
    if origins.intersection(
        {"soundtrack:verified_repeat", "soundtrack:role_consensus"}
    ):
        models.append("sepformer-libri3mix")
    # 影视歌声恢复链：歌手指纹、Spleeter 伴奏、音频标签器和声纹模型都算上。
    if "soundtrack:cinematic_singer" in origins:
        models.extend(
            (
                "bandit-v2-multilingual",
                "spleeter",
                "audio-tagger",
                config.voiceprint_model,
            )
        )
    # 补全过的 turn 还经过 diarization、voxlock 和声纹比对。
    if COMPLETED in origins:
        models.extend(
            (
                "spleeter",
                "audio-tagger",
                "voxlock",
                "pyannote-segmentation-3.0",
                config.diarization_embedding,
                config.voiceprint_model,
            )
        )
    if COMPONENT in origins:
        models.extend(("audio-tagger", config.voiceprint_model))
    # 词/副本恢复走 diarization 锚点；`elif` 保证 faint 单独出现时不会重复记。
    if origins.intersection({WORD, COPY}):
        models.extend(
            (
                "pyannote-segmentation-3.0",
                config.diarization_embedding,
                config.voiceprint_model,
                "audio-tagger",
            )
        )
    elif FAINT in origins:
        models.extend(("pyannote-segmentation-3.0", "audio-tagger"))
    if INTERJECTION in origins:
        models.append(config.voiceprint_model)
    # 词/插话/turn 迁移都直接用到了 voxlock 目标说话人提取。
    if origins.intersection({WORD, INTERJECTION, "voxlock:soundtrack_turn"}):
        models.append("voxlock")
    # `dict.fromkeys` 去重同时保留首次出现的顺序。
    return list(dict.fromkeys(models))
