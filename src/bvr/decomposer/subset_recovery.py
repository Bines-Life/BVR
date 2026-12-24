"""对常规单声道导出仍把几个人混在同一条里的情况重试拆分喵。

思路是穷举 4～5 人的子集估计，并逐项验证后才替换原来的候选。
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..errors import BvrError
from .context import _DecomposerContext
from .four_activity import explains
from .recursive_four import affinity
from .residual_windows import contains_two_voices
from .stereo_recovery import _restore_turn_edges
from .subset_activity import activity_support, observed_overlaps
from .subset_audition import corroborated_pairs
from .subset_refinement import refine_subsets
from .sung_evidence import consistent_role
from .types import _SpeechCandidate

# 写进候选 origins 的来源标记，用来区分「子集拆分」和常规导出。
ORIGIN = "mono:verified_subsets"


def _consider(engine, x, old, signals):
    """校验一组子集估计能否替换旧候选，返回 `(排序后的候选, 新残差)` 或 `None` 喵。

    顺序很重要：先看能不能解释混音，再逐轨分析、恢复边界、做身份与物理校验。
    """
    rate = engine.sample_rate
    if not explains(x, signals, rate):
        return None
    tracks = []
    for v in signals:
        c = engine._analyze_candidate(v, ORIGIN)
        if c is None:
            return None
        tracks.append(_restore_turn_edges(c, v, rate, engine.config.fade_ms))
    # 已经可靠隔离出来的输出要原样保留，包括它精确的波形和 clips；
    # 如果那一轨过不了同样的校验，就维持旧导出不动，别乱改。
    corr = affinity(
        np.stack([c.audio for c in old]), np.stack([c.audio for c in tracks])
    )
    ids, order = linear_sum_assignment(-corr)
    # 相关 > 0.955 且和其他轨都不像（最大干扰 < 0.13）才沿用旧的孤立轨道。
    for i, j in zip(ids, order, strict=True):
        if corr[i, j] > 0.955 and np.max(abs(np.delete(corr[i], j))) < 0.13:
            tracks[j] = old[i]
    z = np.stack([c.audio for c in tracks])
    if not explains(x, z, rate) or not all(
        consistent_role(engine, c.audio, "speech") for c in tracks
    ):
        return None
    if not activity_support(engine, x, tracks) or not corroborated_pairs(
        x, z, engine._pair_separator, engine._wideband, engine._blind_separator, rate
    ):
        return None
    engine._assign_known_identities([c for c in tracks if ORIGIN in c.origins])
    known = [c.speaker_id for c in tracks if c.speaker_id]
    # 身份模糊，或者两条轨被判成了同一个已知说话人，都直接否决。
    if any(c.identity_ambiguous for c in tracks) or len(known) != len(set(known)):
        return None
    # order 里的位置跟旧候选对齐，其余排在后面。
    rest = [i for i in range(len(z)) if i not in order]
    return [tracks[i] for i in (*order, *rest)], x - z.sum(0)


def recover_subsets(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """穷举 4～5 人子集拆分，找到第一个通过全部校验的结果就返回喵。

    不满足前提（未知人数、未开盲发现、已有人物身份等）或没有结果时返回 `None`。
    """
    cfg = engine.config
    rate = engine.sample_rate
    # 这段逻辑只服务于「短音频、未知人数、无身份标签」的单声道常规导出场景。
    if (
        cfg.num_speakers != -1
        or engine._music_first_state is not None
        or not cfg.enforce_extraction_consistency
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_blind_speaker_separation
        or cfg.continuous_sepformer_stems
        or not 1 <= len(old) < min(5, cfg.max_speakers)
        or not 2 * rate <= len(x) <= 10 * rate
        or rate != 16000
        or cfg.max_speakers < 4
        or any(c.speaker_id or c.identity_ambiguous for c in old)
        or engine._diarizer is None
        or engine._semantic is None
        or engine._blind_separator is None
        or engine._pair_separator is None
        or not engine._pair_separator.available
        or engine._wideband is None
        or not engine._wideband.available
    ):
        return None
    try:
        if not consistent_role(engine, x, "speech") or not observed_overlaps(engine, x):
            return None
        # 只有带混响、环境声和擦音的残差很大是常态，光看残差说明不了问题。
        if not contains_two_voices(engine, old):
            return None
        # 人数从 max(4, 现有+1) 试到 min(max_speakers, 5)，逐个子集估计过一遍。
        for count in range(max(4, len(old) + 1), min(cfg.max_speakers, 5) + 1):
            for y in refine_subsets(
                x, count, engine._blind_separator, engine._pair_separator, rate
            ):
                accepted = _consider(engine, x, old, y)
                if accepted is not None:
                    return accepted
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        return None
    return None
