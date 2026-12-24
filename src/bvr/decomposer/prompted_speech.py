"""用第二个模型做提示式抽取，逐个确认盲分离出来的短片段里每个声音都还在喵。"""

from __future__ import annotations

import numpy as np

from ..audio import normalize_level
from .context import _DecomposerContext
from .shift_consensus import separation_views, stable_groups
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .sung_evidence import correlation
from .types import _SpeechCandidate

# 经过 target extraction 二次确认的候选来源标记
ORIGIN = "sepformer:target_checked"


def _voice_response(engine, x, part, test, sources, j, anchored):
    """把 `part` 当 reference 喂给 extractor，判断第 j 路是否在整段和 `test` 区间都占优喵。"""
    r = engine.sample_rate
    # 片段短于 0.6 秒或没有 extractor 时直接判否
    if len(part) < 0.60 * r or engine._extractor is None:
        return False
    # VoxLock 会忽略 3 秒以下的 reference，转而从混合里自动注册。这里把 enrollment
    # 那半段重复拼接凑够接口要求，但只给 *另一半* 打分，避免它在那次 prompt 里已出现过。
    unit = np.pad(part, (0, round(0.09 * r)))
    cue = np.tile(unit, max(1, int(np.ceil(3.2 * r / len(unit)))))
    probe = engine._extractor.extract(
        np.pad(x, (0, max(0, 4 * r - len(x)))), reference=normalize_level(cue)
    )[: len(x)]
    whole = [correlation(probe, s) for s in sources]
    local = [correlation(probe[test], s[test]) for s in sources]

    def rival(scores):
        """返回除第 j 路以外其他路里的最高分，当作竞争对手喵。"""
        return max(s for k, s in enumerate(scores) if k != j)

    # 整段上必须明显赢：绝对分 >= 0.78，且领先第二名至少 0.30
    if whole[j] < 0.78 or whole[j] - rival(whole) < 0.30:
        return False
    # 留出段上分数够高且领先就放行；否则只有带 anchor 时允许较低门槛（0.50 且不输）
    if local[j] >= 0.78 and local[j] - rival(local) >= 0.18:
        return True
    return anchored and local[j] >= 0.50 and local[j] >= rival(local)


def matches_held_out(engine, x, sources, c, j, anchored):
    """把候选的 clips 位置拆成两半，互为 enrollment/test 各测一次，两次都过才算匹配喵。"""
    rate = engine.sample_rate
    positions = np.concatenate(
        [np.arange(round(lo * rate), round(hi * rate)) for lo, hi, _ in c.clips]
    )
    one, two = np.array_split(positions, 2)
    return all(
        _voice_response(engine, x, sources[j][enroll], test, sources, j, anchored)
        for enroll, test in ((one, two), (two, one))
    )


def prompted_dialogue(
    engine: _DecomposerContext,
    x: np.ndarray,
    guides: list[_SpeechCandidate],
    *,
    views: list[np.ndarray] | None = None,
) -> list[_SpeechCandidate] | None:
    """对 2～10 秒的短输入尝试稳定分组 + 提示式校验，成功时返回候选列表，否则 None 喵。"""
    rate = engine.sample_rate
    # 只在开了 target extraction 且时长在 [2, 10] 秒内时启用，太长太短都不划算
    if (
        engine._extractor is None
        or not engine.config.enable_target_extraction
        or not 2 * rate <= len(x) <= 10 * rate
    ):
        return None
    if views is None:
        views = separation_views(engine, x)
    # 从尽量多的人开始试（最多 3 个），不行再降人数
    for count in range(min(3, engine.config.max_speakers), 1, -1):
        options = stable_groups(views, x, count, rate)
        for groups in options:
            sources = project_speech(x, list(groups), rate)
            candidates = []
            for j, z in enumerate(sources):
                c = engine._analyze_candidate(z, ORIGIN)
                if c is None:
                    break
                c = _restore_turn_edges(c, z, rate, engine.config.fade_ms)
                # 某个 guide 几乎就是当前这一路，且跟其他路都不相关，就当作有 anchor 佐证
                anchored = any(
                    correlation(g.audio, z) > 0.93
                    and all(
                        abs(correlation(g.audio, b)) < 0.16
                        for k, b in enumerate(sources)
                        if k != j
                    )
                    for g in guides
                )
                if not matches_held_out(engine, x, sources, c, j, anchored):
                    break
                candidates.append(c)
            if len(candidates) == count:
                engine._assign_known_identities(candidates)
                ids = [c.speaker_id for c in candidates if c.speaker_id]
                # 已识别出来的 speaker_id 之间不许撞车，撞了就换下一组
                if len(ids) == len(set(ids)):
                    return candidates
        # 别因为两路检验条件更少，就把解释不了的稳定第三路硬塞给某两个人喵；
        # 有稳定分组却没通过校验时直接收手。
        if options:
            break
    return None
