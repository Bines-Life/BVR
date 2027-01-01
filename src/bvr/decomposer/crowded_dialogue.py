"""在拥挤的短对话上用留出的波形提取结果来核验说话人数量喵。"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..separation.wideband import WidebandSeparator
from .config import DecompositionConfig
from .context import _DecomposerContext
from .four_activity import explains, supports_activity
from .pair_audition import pair_auditions
from .peel_coverage import high_peels, retains_guides
from .recursive_four import affinity, recursive_images
from .stereo_recovery import _restore_turn_edges
from .subset_progress import pulse_options
from .sung_evidence import consistent_role
from .types import _SpeechCandidate

# 成对试听后验证通过时的来源标记
ORIGIN = "mono:verified_pair_auditions"


def _audition(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    y: np.ndarray,
    pair: WidebandSeparator,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """逐路分析并试听一组分离波形，通过全部校验返回候选列表和残差，否则返回 None 喵。"""
    rate = engine.sample_rate
    result = []
    for v in y:
        c = engine._analyze_candidate(v, ORIGIN)
        if c is None:
            return None
        c = _restore_turn_edges(c, v, rate, engine.config.fade_ms)
        if not consistent_role(engine, c.audio, "speech"):
            return None
        result.append(c)
    z = np.stack([c.audio for c in result])
    # 每一对在导出的波形上都必须同时听得见。
    # 除 cue 测试外，也要尊重显式配置的声纹标准
    cfg = engine.config
    custom = (
        cfg.extraction_consistency_threshold
        != DecompositionConfig.extraction_consistency_threshold
        or cfg.extraction_consistency_margin
        != DecompositionConfig.extraction_consistency_margin
    )
    if not explains(x, z, rate) or not supports_activity(
        engine, x, result, check_embedding=custom
    ):
        return None
    heard = pair_auditions(x, z, pair, rate, **pulse_options(engine))
    if heard is None:
        return None
    # 引导者比最终轨道还多时，要确认引导者的声音仍然被保留下来
    if len(old) > len(result) and not retains_guides(x, old, z, heard, rate):
        return None
    engine._assign_known_identities(result)
    known = [c.speaker_id for c in result if c.speaker_id]
    # 有身份歧义或已知身份重复都不接受
    if any(c.identity_ambiguous for c in result) or len(known) != len(set(known)):
        return None
    # 即使引导者比最终轨道多，也用最匹配的唯一引导者来命名；不会删掉任何
    # 已知/声册身份
    _, order = linear_sum_assignment(-affinity(np.stack([c.audio for c in old]), z))
    indices = [*order, *(i for i in range(len(z)) if i not in order)]
    return [result[i] for i in indices], x - z.sum(0)


def crowded_dialogue(
    engine: _DecomposerContext, x: np.ndarray, old: list[_SpeechCandidate]
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """尝试把 3～5 位拥挤说话人的对话拆成更多轨道，返回排序后的候选与残差或 None 喵。"""
    rate = engine.sample_rate
    pair = engine._pair_separator
    wide = engine._wideband
    narrow = engine._blind_separator
    # 一串前置条件：人数范围、采样率、时长、分离器可用性和引导者状态都得满足
    if (
        not 3 <= len(old) <= 5
        or engine.config.max_speakers < 4
        or rate != 16000
        or not 2 * rate <= len(x) <= 8 * rate
        or wide is None
        or not wide.available
        or pair is None
        or not pair.available
        or narrow is None
        or engine._diarizer is None
        or any(c.identity_ambiguous or c.speaker_id for c in old)
        or not consistent_role(engine, x, "speech")
    ):
        return None
    guides = np.stack([c.audio for c in old])
    reducible = high_peels(old, rate)
    # 先试 5 路再试 4 路；4 路只有在高剥离支持时才试
    for count in (5, 4):
        if count > engine.config.max_speakers or (count == 4 and not reducible):
            continue
        y = recursive_images(
            x, guides, wide, narrow, rate, count=count, **pulse_options(engine)
        )
        if y is None or not explains(x, y, rate):
            continue
        result = _audition(engine, x, old, y, pair)
        if result is not None:
            return result
        # 第五路已经独立恢复出来却没过验证时，不要降级到更少人数把它丢掉
        if count == 5:
            return None
    return None
