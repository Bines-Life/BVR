"""拟议中的声音和它的主人对不上时，否决这段短促的 sung-bus 迁移喵。

只处理尚未提交的迁移结果：逐段验证是否和朗读者明显不是同一个人，
矛盾的短促 burst 直接归零，其余保留。"""

import numpy as np

from ..audio import normalize_level
from ..errors import BvrError
from .audio_ops import _embed_engine_bounded
from .short_turn_identity import _preference
from .soundtrack_word_identity import _reference


def distinct_from_reader(engine, word, reader):
    """两条互不相交的参考必须能从两个方向把候选词和朗读者区分开喵。

    `word` 要短于 0.8 秒、不少于 0.10 秒；`reader` 长度至少是它的两倍。
    两半参考轮流当锚点，最后再拿真实混合做一次二选一测试。
    """
    rate = engine.sample_rate
    # 词太短/太长，或者朗读者素材不够长（不足以切成两半），都不做判断
    if (
        engine._extractor is None
        or not 0.10 * rate <= len(word) <= 0.8 * rate
        or len(reader) < 2 * max(len(word), 0.8 * rate)
    ):
        return False
    halves = np.array_split(reader, 2)
    embed = lambda z: _embed_engine_bounded(engine, normalize_level(z), rate)
    query = embed(word)
    for anchor, held in (halves, halves[::-1]):
        v = embed(anchor)
        # 短音节对自己的朗读者也常常得分很低。所以拿另一半里同样短的样本
        # 来对比，绝不拿 anchor 自己当对手喵。
        starts = np.unique(np.linspace(0, len(held) - len(word), 9, dtype=int))
        clips = [held[k : k + len(word)] for k in starts]
        levels = np.array([np.linalg.norm(z) for z in clips])
        scores = [
            float(v @ embed(z))
            for z, level in zip(clips, levels, strict=True)
            if level > max(1e-7, 0.22 * levels.max())
        ]
        # 有效短样本不足 3 个，分位数没意义，直接放弃
        if len(scores) < 3:
            return False
        margin = engine.config.extraction_consistency_margin
        # 候选词和锚点的相似度必须远低于“朗读者自己和别的短样本”的下分位
        if float(v @ query) + margin >= np.quantile(scores, 0.15):
            return False

    # 把真正拟议的输出和另一段独立录制的短语放在一起。留出的 prompt 必须
    # 选朗读者，而单词必须选另一边；交换两半、改电平和错位之后也要成立喵。
    q = _reference(word, rate)
    for anchor, held, shift, gain in (
        (*halves, 0.19, 1.05),
        (*reversed(halves), 0.43, 0.95),
    ):
        a = _reference(anchor, rate)
        b = np.roll(q, round(shift * rate)) * gain
        mix = a + b

        # 两个 prompt 都要明确偏袒朗读者这一边
        match = min(
            _preference(engine, prompt, mix, a, b)
            for prompt in (a, _reference(held, rate))
        )
        if match < 0.35:
            return False
        candidate = _preference(engine, q, mix, a, b)
        # 候选词必须自己站到另一边，而且和朗读者偏好的差距要够大
        if candidate >= 0 or match - candidate < 0.45:
            return False
    return True


def keep_reader_bursts(engine, wave, spans, references):
    """从拟议中（还没提交的）迁移里只删掉自相矛盾的 burst，返回保留下来的区间。

    `wave` 会被原地清零那些判定为像别人声音的片段；判断过程抛异常时按
    “没证据反对”处理，保留原片段别误删喵。
    """
    rate = engine.sample_rate
    kept = []
    for a, b in spans:
        sl = slice(round(a * rate), round(b * rate))
        try:
            different = references and all(
                distinct_from_reader(engine, wave[sl], ref) for ref in references
            )
        except (BvrError, RuntimeError, ValueError, OSError):
            different = False  # 检查跑失败不等于前面的证据被推翻，就放行吧。
        if different:
            wave[sl] = 0
        else:
            kept.append((a, b))
    return kept
