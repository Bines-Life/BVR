"""把已经验证过的混合 guide 拆开，不去重写另一位已经隔离好的说话人喵。"""

from __future__ import annotations

import numpy as np

from .context import _DecomposerContext
from .residual_windows import contains_two_voices
from .sung_evidence import correlation
from .types import _SpeechCandidate
from .wideband_dialogue import verified_render, wideband_dialogue


def _owners(
    anchor: _SpeechCandidate,
    mixed: _SpeechCandidate,
    candidates: list[_SpeechCandidate],
    rate: int,
) -> list[int] | None:
    """确认 ``anchor`` 对应哪条 candidate，并求 ``mixed`` 由剩下哪两条拼成。

    返回两条 candidate 的索引（按与 ``mixed`` 的相关度从高到低），不合要求返回 ``None`` 喵。
    """
    scores = [correlation(anchor.audio, c.audio) for c in candidates]
    i = int(np.argmax(scores))
    remaining = [j for j in range(3) if j != i]
    # anchor 必须高度匹配唯一一条，其他两条不能和它相关，身份和波形距离也要一致
    if (
        scores[i] < 0.94
        or any(abs(scores[j]) > 0.18 for j in remaining)
        or anchor.speaker_id != candidates[i].speaker_id
        or np.linalg.norm(anchor.audio - candidates[i].audio)
        > 0.35 * np.linalg.norm(anchor.audio)
    ):
        return None
    # 混合 guide 得同时承载剩下两把声音，不能只和其中一个相关。
    # 整段录音只用一组非负拟合增益；如果每个 tile 各调各的，
    # 丢了或换掉某句都会被掩盖。
    matrix = np.column_stack([candidates[j].audio for j in remaining]).astype(float)
    gains, _, rank, _ = np.linalg.lstsq(matrix, mixed.audio, rcond=None)
    # 两条必须线性独立，增益限制在 [0.35, 1.8] 之间，太偏就说明拼不出来
    if rank != 2 or np.any(gains < 0.35) or np.any(gains > 1.8):
        return None
    explained = matrix * gains
    norm = np.linalg.norm(mixed.audio)
    # 任一重建分量太弱（低于 mixed 范数的 18%），等于有一条是凑数的
    if norm == 0 or np.min(np.linalg.norm(explained, axis=0)) < 0.18 * norm:
        return None
    error = mixed.audio - explained.sum(axis=1)
    if np.linalg.norm(error) > 0.35 * norm:
        return None
    # 拆分过程中不能把某段原本存在的明显语句弄丢，每 0.32 秒一段检查残差
    width = round(0.32 * rate)
    for lo in range(0, len(error), width):
        target = np.linalg.norm(mixed.audio[lo : lo + width])
        if (
            target > 0.08 * norm
            and np.linalg.norm(error[lo : lo + width]) > 0.57 * target
        ):
            return None
    return sorted(
        remaining, key=lambda j: -correlation(mixed.audio, candidates[j].audio)
    )


def _loses_phrase(change: np.ndarray, sources: list[np.ndarray], rate: int) -> bool:
    """新增的 residual 是否吃掉了某把独立听到过的声音里的一段连贯语音。

    命中返回 ``True``，也就是这次修改会丢句子喵。
    """
    width = round(0.32 * rate)
    for source in sources:
        # 以半个窗为步长滑动，避免句子刚好跨在窗口边界上被漏掉
        starts = range(0, len(source), max(1, width // 2))
        frames = [source[i : i + width] for i in starts]
        powers = [float(y @ y) for y in frames]
        # 能量低于最强帧 2% 的窗不参与判断，基本是静音
        floor = max(1e-10, 0.02 * max(powers))
        for i, y, power in zip(starts, frames, powers, strict=True):
            # 看这段语音的能量是否被削减了；只看 residual 音量的话，
            # 分不清是丢了句子还是无关背景。
            if power >= floor and abs(change[i : i + len(y)] @ y) > 0.10 * power:
                return True
    return False


def split_verified_pair(
    engine: _DecomposerContext,
    mix: np.ndarray,
    guides: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """把含两把声音的 guide 拆成两条并返回新候选与残差，条件不满足返回 ``None``。

    只有在若干配置开关都允许盲分离、且宽带见证可用时才动手喵。
    """
    cfg, rate = engine.config, engine.sample_rate
    witness = getattr(engine, "_wideband", None)
    # 一长串前置条件：见证可用、恰好两条 guide、时长 2～8 秒、人数配置放宽、
    # 无 music-first 状态、盲分离相关开关打开、且各依赖组件齐全
    if (
        witness is None
        or not witness.available
        or len(guides) != 2
        or not 2 * rate <= len(mix) <= 8 * rate
        or cfg.num_speakers != -1
        or cfg.max_speakers < 3
        or engine._music_first_state is not None
        or not cfg.enable_blind_speaker_separation
        or not cfg.enable_blind_speaker_discovery
        or cfg.continuous_sepformer_stems
        or not cfg.enforce_extraction_consistency
        or engine._diarizer is None
        or engine._semantic is None
        or engine._blind_separator is None
    ):
        return None
    # 恰好只有一条 guide 里混着两把声音，否则不知道该拆哪条
    mixed = [i for i, c in enumerate(guides) if contains_two_voices(engine, [c])]
    if len(mixed) != 1:
        return None
    m = mixed[0]
    # 两个人里谁对应已有 gallery ID 不能靠猜，有 ID 就直接放弃
    if guides[m].speaker_id is not None:
        return None
    candidates = wideband_dialogue(engine, mix, guides, None)
    if not candidates:
        return None
    # 另一条 guide 作为 anchor，定位 candidates 里对应的那一位以及拆分后的两条
    owned = _owners(guides[1 - m], guides[m], candidates, rate)
    if owned is None:
        return None
    result = list(guides)
    result[m] = candidates[owned[0]]
    result.append(candidates[owned[1]])
    # 拆分后从 mix 里减掉所有结果，残差过大或丢了句子都不接受
    rem = mix - sum((c.audio for c in result), start=np.zeros_like(mix))
    if np.linalg.norm(rem) > 0.18 * np.linalg.norm(mix) or _loses_phrase(
        rem - residual, [c.audio for c in candidates], rate
    ):
        return None
    return (result, rem) if verified_render(engine, mix, result, guides) else None
