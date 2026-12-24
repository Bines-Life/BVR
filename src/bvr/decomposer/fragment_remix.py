"""从经过独立交叉证实的一组碎片里，恢复出完整的说话人喵。"""

from __future__ import annotations

import numpy as np

from ..errors import BvrError
from .remix_checks import follows_gain, survives_exclusions
from .remix_conservation import anchored_fit, retains_fragments
from .remix_residual import agreed_corrections, supported_residual
from .remix_sources import checked_render, group_sources
from .residual_witness import explains_mixture


def verified_fragment_remix(engine, mix, old, views):
    """对一组完整的旧碎片做重混与验证，成功返回渲染结果，失败返回 None喵。"""
    # 完整的一组旧轨道可以整组恢复，既不用从混音残渣里硬造语音，
    # 也不用看模型有几个槽位脸色行事。
    rate = engine.sample_rate
    witness = getattr(engine, "_wideband", None)
    # 需要宽带模型可用、旧轨道 3~6 条、混音 2~8 秒，而且旧轨道能解释混音。
    if (
        witness is None
        or not witness.available
        or not 3 <= len(old) <= 6
        or not 2 * rate <= len(mix) <= 8 * rate
        or not explains_mixture(mix, np.stack([c.audio for c in old]), rate)
    ):
        return None
    # 先按 2 路分组提取源，再核对增益跟随关系。
    s = group_sources(engine, mix, old, views, 2)
    if s is None or not follows_gain(mix, s.sums, s.wide, witness, rate):
        return None
    base = checked_render(engine, mix, s, s.sums)
    if base is None:
        return None
    # 可选的谱修复不能反过来破坏已经被证实的和喵。
    try:
        y = supported_residual(
            mix, s.sums, s.narrow, s.wide, s.clips, rate, engine.config.fade_ms
        )
        # 只有修正确实改变了结果（> 1%）、残差更小、仍能解释混音且增益跟随，
        # 才采用修复后的版本。
        if (
            np.linalg.norm(y - s.sums) > 0.01 * np.linalg.norm(s.sums)
            and np.linalg.norm(mix - y.sum(axis=0)) < np.linalg.norm(base[1])
            and explains_mixture(mix, y, rate)
            and follows_gain(mix, y, s.wide, witness, rate)
        ):
            found = checked_render(engine, mix, s, y)
            if found is not None:
                return found
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        pass
    return base


def verified_fragment_triplet(engine, mix, old, views):
    """按 3 路分组恢复碎片组，仅在均值和一致性检查都通过时返回渲染结果喵。"""
    s = group_sources(engine, mix, old, views, 3)
    if s is None:
        return None
    rate = engine.sample_rate
    y, narrow, wide = agreed_corrections(
        mix, s.sums, s.narrow, s.wide, s.clips, rate, engine.config.fade_ms
    )
    # 只把「单独成组」的旧碎片当作必须保留的锚点。
    retained = [i for i, g in enumerate(s.pieces) if len(g) == 1]
    # 过不了锚定拟合或排除法稳健性检验，就不收工。
    if not anchored_fit(
        mix, s.previous, y, narrow, wide, retained, rate
    ) or not survives_exclusions(mix, y, wide, engine._wideband, rate):
        return None
    return checked_render(engine, mix, s, y, conserve=retains_fragments)
