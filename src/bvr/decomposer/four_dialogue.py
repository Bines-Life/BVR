"""对短单声道对话核验四条独立人声。

适用条件很窄：16 kHz、2~8 秒、旧轨道有 3 或 4 条且都匿名，再配合宽带分离器和 diarizer 复核。
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .context import _DecomposerContext
from .four_activity import explains, supports_activity
from .recursive_four import affinity, recursive_images
from .stereo_recovery import _restore_turn_edges
from .subset_progress import pulse_options
from .sung_evidence import consistent_role
from .types import _SpeechCandidate

ORIGIN = "mono:verified_four_speakers"


def recover_four(
    engine: _DecomposerContext,
    mix: np.ndarray,
    old: list[_SpeechCandidate],
    *,
    local_only: bool = False,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """尝试把短单声道混音重建成 4 条已验证的人声，成功返回 (候选列表, 残差)，否则 None喵。"""
    rate, wide = engine.sample_rate, getattr(engine, "_wideband", None)
    checks = {"strict": True} if local_only else {}
    # 前置条件：采样率、时长、轨道数、人数上限、宽带模型和 diarizer 缺一不可，
    # 而且旧轨道必须都是匿名且不模糊的，否则不归这条路管。
    if (
        rate != 16000
        or not 2 * rate <= len(mix) <= 8 * rate
        or len(old) not in (3, 4)
        or engine.config.max_speakers < 4
        or wide is None
        or not (wide.has_local_weights if local_only else wide.available)
        or engine._blind_separator is None
        or engine._diarizer is None
        or any(c.identity_ambiguous or c.speaker_id for c in old)
        or not consistent_role(engine, mix, "speech", **checks)
    ):
        return None
    guides = np.stack([c.audio for c in old])
    # 以旧轨道为 guide 做递归镜像分离；解释不了混音就直接放弃。
    signals = recursive_images(
        mix,
        guides,
        wide,
        engine._blind_separator,
        rate,
        local_only=local_only,
        **pulse_options(engine),
    )
    if signals is None or not explains(mix, signals, rate):
        return None
    # 用匈牙利算法把旧轨道和新信号一一配对，按相干度从高到低排。
    corr = affinity(guides, signals)
    i, order = linear_sum_assignment(-corr)
    # 旧轨道本来就有 4 条且每条都各自对应得很好，说明不用重建了。
    if len(old) == 4 and np.min(corr[i, order]) >= 0.90:
        return None  # 提议的各个声音已经各自单独表示了。
    result = []
    for j in [*order, *(k for k in range(4) if k not in order)]:
        y = signals[j]
        c = engine._analyze_candidate(y, ORIGIN)
        if c is None:
            return None
        c = _restore_turn_edges(c, y, rate, engine.config.fade_ms)
        if not consistent_role(engine, c.audio, "speech", **checks):
            return None
        result.append(c)
    actual = np.stack([c.audio for c in result])
    # 重建后的 4 条轨道既要能解释混音，也要通过活动与声纹双重校验。
    if not explains(mix, actual, rate) or not supports_activity(
        engine, mix, result, **checks
    ):
        return None
    engine._assign_known_identities(result)
    known = [c.speaker_id for c in result if c.speaker_id]
    # 还有身份模糊的轨道、或已知身份出现重复，都不能交差。
    if any(c.identity_ambiguous for c in result) or len(set(known)) != len(known):
        return None
    return result, mix - actual.sum(0)
