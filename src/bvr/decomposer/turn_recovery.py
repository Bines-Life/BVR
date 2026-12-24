"""当重复出现的独白轮次能指认出重叠波形时，把漏掉的说话人找回来喵。

独白线索来自 diarizer，因此不依赖分离器输出哪一路对应谁。
"""

import numpy as np

from ..errors import BvrError
from .context import _DecomposerContext
from .recursive_four import affinity
from .sung_evidence import consistent_role
from .turn_export import eligible, render_turns, verified_export
from .turn_observation import observed_turns
from .turn_sources import turn_images
from .types import _SpeechCandidate


def recover_turns(
    engine: _DecomposerContext,
    mix: np.ndarray,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """从混音里按独白线索恢复缺失说话人，成功返回 `(候选, 残差)`，否则 `None` 喵。

    只处理旧候选数为 1～2（且未达 `max_speakers` 上限）、残差足够大、条件齐备的短音频。
    """
    # 旧候选已经到两位、或残差不到混音的 18%，就不值得再折腾。
    if (
        not 1 <= len(old) < min(3, engine.config.max_speakers)
        or not eligible(engine, mix, old)
        or np.linalg.norm(residual) < 0.18 * np.linalg.norm(mix)
    ):
        return None
    try:
        # 恢复后的说话人数应比旧候选多一人，交给 diarizer 观察至少有这么多人。
        support = observed_turns(engine, mix, len(old) + 1)
        if support is None or not consistent_role(engine, mix, "speech"):
            return None
        images = turn_images(engine, mix, support)
        tracks = render_turns(engine, images) if images is not None else None
        if tracks is None:
            return None
        corr = affinity(
            np.stack([c.audio for c in old]), np.stack([c.audio for c in tracks])
        )
        retained: set[int] = set()
        # 旧候选如果能和某条新轨高相关（> 0.955）且不串别人（干扰 < 0.13），
        # 就沿用旧轨，保住原本精确的波形与 clip；但一个位置只能被占一次。
        for guide, row in zip(old, corr, strict=True):
            k = int(np.argmax(row))
            if row[k] > 0.955 and max(abs(np.delete(row, k))) < 0.13:
                if k in retained:
                    return None
                tracks[k] = guide
                retained.add(k)
        return verified_export(engine, mix, old, tracks, support)
    except (BvrError, OSError, ValueError, RuntimeError, np.linalg.LinAlgError):
        return None
