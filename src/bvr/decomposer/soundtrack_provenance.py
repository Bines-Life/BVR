"""Record models used for local dialogue/song transfers on the exported tracks."""

from .soundtrack_completion import ORIGIN as COMPLETED
from .soundtrack_faint import ORIGIN as FAINT
from .soundtrack_interjection import ORIGIN as INTERJECTION
from .soundtrack_returned_copy import ORIGIN as COPY
from .soundtrack_sung_component import ORIGIN as COMPONENT
from .soundtrack_words import ORIGIN as WORD


def transfer_models(origins, config):
    origins = set(origins)
    models = []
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
    if origins.intersection(
        {"soundtrack:verified_repeat", "soundtrack:role_consensus"}
    ):
        models.append("sepformer-libri3mix")
    if "soundtrack:cinematic_singer" in origins:
        models.extend(
            (
                "bandit-v2-multilingual",
                "spleeter",
                "audio-tagger",
                config.voiceprint_model,
            )
        )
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
    if origins.intersection({WORD, INTERJECTION, "voxlock:soundtrack_turn"}):
        models.append("voxlock")
    return list(dict.fromkeys(models))
