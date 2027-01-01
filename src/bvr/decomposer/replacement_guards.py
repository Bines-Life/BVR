"""普通匿名盲分离的二次复核前提，不加载额外模型。"""

from __future__ import annotations

import numpy as np

from .._audio_clock import finite_real
from .activity_identity import valid_embedding
from .context import _DecomposerContext
from .types import _SpeechCandidate

BLIND = "sepformer:sepformer_3mix"
RECOVERED = "sepformer:voiceprint_recovery"


def anonymous(c: _SpeechCandidate, x: np.ndarray) -> bool:
    return bool(
        c.speaker_id is None
        and not c.identity_ambiguous
        and c.display_name is None
        and bool(c.clips)
        and 0.0 < finite_real(c.confidence, "speech confidence") <= 1
        and valid_embedding(c.embedding)
        and isinstance(c.audio, np.ndarray)
        and not np.ma.isMaskedArray(c.audio)
        and c.audio.shape == x.shape
        and c.audio.dtype.kind == "f"
        and np.isfinite(c.audio).all()
        and np.any(c.audio)
    )


def standard_session(engine: _DecomposerContext) -> bool:
    cfg = engine.config
    return not (
        cfg.speaker_count_mode != "adaptive"
        or cfg.identity_review != "auto"
        or cfg.single != "all"
        or cfg.gallery_guided
        or cfg.refine_crowded_speech
        or cfg.cinematic_vocals
        or cfg.recover_dialogue_gaps
        or cfg.legacy_raw_context
        or cfg.continuous_sepformer_stems
        or not cfg.enable_blind_speaker_separation
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_diarization
        or not cfg.enable_target_extraction
        or not cfg.enforce_extraction_consistency
        or not cfg.enable_crosstalk_gating
        or engine._music_first_state is not None
        or engine._pending_speech_bus is not None
        or engine._gallery is not None
        or engine._gallery_warning
        or engine._blind_separator is None
        or engine._semantic is None
        or engine._diarizer is None
    )


def anonymous_group(
    engine: _DecomposerContext, mix: np.ndarray, group: list[_SpeechCandidate]
) -> bool:
    """所有证据都属于当前波形和同一声纹空间。"""
    if (
        engine.sample_rate != 16000
        or not isinstance(mix, np.ndarray)
        or np.ma.isMaskedArray(mix)
        or mix.ndim != 1
        or mix.dtype.kind != "f"
        or not np.isfinite(mix).all()
        or not np.any(mix)
        or not group
    ):
        return False
    dim = getattr(getattr(engine, "_embedder", None), "dim", None)
    try:
        return all(
            isinstance(c, _SpeechCandidate)
            and anonymous(c, mix)
            and c.identity_model is None
            and c.identity_score is None
            and c.embedding.shape == group[0].embedding.shape
            and (dim is None or c.embedding.size == dim)
            for c in group
        )
    except (TypeError, ValueError):
        return False
