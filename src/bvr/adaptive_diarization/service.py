"""把各个职责单一的混入类拼成最终自适应 diarizer 的组装点喵。"""

from __future__ import annotations

from .process import _AdaptiveProcessMixin
from .runtime import _AdaptiveRuntimeMixin
from .slots import _AdaptiveSlotMixin
from .timeline import _AdaptiveTimelineMixin


class AdaptivePyannoteDiarizer(
    _AdaptiveProcessMixin,
    _AdaptiveTimelineMixin,
    _AdaptiveSlotMixin,
    _AdaptiveRuntimeMixin,
):
    """按 chunk 聚类说话人 slot，并估计匿名的说话人数喵。

    优先用干净的 solo 片段提取声纹，只有 overlap 的 slot 也会贡献一个低权重嵌入。
    说话人数和最终聚类走匿名 silhouette 模型选型，才不用固定余弦阈值那种笨办法呢。
    """
