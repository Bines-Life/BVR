"""残差事件只有在原混音的同一时间段也有支持时才输出喵。"""

from ..soundscape import EventRegion, SoundscapeFrame, smooth_and_merge_frames


def supported_regions(
    frames: list[SoundscapeFrame],
    mixture_frames: list[SoundscapeFrame],
    support_threshold: float,
) -> list[EventRegion]:
    """过滤残差事件区域，只保留原混音在同一时段有足够分数的那些喵。"""
    regions = smooth_and_merge_frames(frames)
    supported_regions: list[EventRegion] = []
    for region in regions:
        # 未知类别没有可对照的标签，直接放行
        if region.family == "unknown":
            supported_regions.append(region)
            continue
        # music 和 singing 视为同一族，命中任一即算支持
        families = (
            {"music", "singing"}
            if region.family in {"music", "singing"}
            else {region.family}
        )
        supported = False
        for mixture_frame in mixture_frames:
            overlap = min(region.end, mixture_frame.end) - max(
                region.start, mixture_frame.start
            )
            # 重叠不足 0.05 秒的帧不算证据，免得蹭边过关
            if overlap <= 0.05:
                continue
            scores = dict(mixture_frame.scores)
            if any(scores.get(name, 0.0) >= support_threshold for name in families):
                supported = True
                break
        if supported:
            supported_regions.append(region)
    return supported_regions
