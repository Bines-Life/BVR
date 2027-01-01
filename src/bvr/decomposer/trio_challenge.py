"""只在常规匿名三人恢复成功后，用已缓存的模型核实两条轨是否混入同一人。"""

from __future__ import annotations

import numpy as np

from ..errors import BvrError
from .context import _DecomposerContext
from .extension_evidence import _claimed
from .four_challenge import challenge_four
from .independent_speech import ORIGIN
from .replacement_guards import BLIND, anonymous_group, standard_session
from .types import _SpeechCandidate


def challenge_trio(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
    candidates: list[_SpeechCandidate],
    accepted: tuple[list[_SpeechCandidate], np.ndarray],
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """额外复核失败时让调用方逐样本沿用刚通过的三轨及其残差。"""
    try:
        current, remaining = accepted
        tracks = [*old, *candidates, *current]
        cfg = engine.config
        if (
            len(old) != 3
            or len(current) != 3
            or len(candidates) != 3
            or cfg.num_speakers != -1
            or cfg.max_speakers < 4
            or not 2 * engine.sample_rate <= len(x) <= 8 * engine.sample_rate
            or not standard_session(engine)
            or engine._gallery_snapshot is not None
            or engine._wideband is None
            or not anonymous_group(engine, x, tracks)
            or any(c.origins != (BLIND,) for c in old)
            or any(c.origins != (ORIGIN,) for c in candidates)
            or any(np.any(c.audio[~_claimed(c, engine.sample_rate)]) for c in tracks)
        ):
            return None
        retained = 0
        for previous, track in zip(old, current, strict=True):
            if track.origins == (BLIND, "retained_consensus_guide"):
                if track.audio is not previous.audio:
                    return None
                retained += 1
            elif not any(track is candidate for candidate in candidates):
                return None
        # 已保留两条原轨的情况，不符合一条独立人声加两条混合轨的假设。
        if retained > 1:
            return None

        # 候选被筛除时，旧残差可能还扣着不在本组中的声音。
        norm = np.linalg.norm(x)
        if not 1e-7 <= norm < np.inf:
            return None
        for tracks, rem in ((old, residual), (current, remaining)):
            actual = x - np.stack([c.audio for c in tracks]).sum(0)
            if (
                not isinstance(rem, np.ndarray)
                or np.ma.isMaskedArray(rem)
                or rem.shape != x.shape
                or not np.linalg.norm(actual - rem) <= 1e-5 * norm
                or (tracks is old and np.linalg.norm(actual) < 0.30 * norm)
            ):
                return None
        return challenge_four(engine, x, old, current)
    except (
        BvrError,
        RuntimeError,
        ValueError,
        OSError,
        TypeError,
        ArithmeticError,
        np.linalg.LinAlgError,
    ):
        return None
