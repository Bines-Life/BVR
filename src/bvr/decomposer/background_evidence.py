"""Only emit residual events supported by the same interval in the original mix."""

from ..soundscape import EventRegion, SoundscapeFrame, smooth_and_merge_frames


def supported_regions(
    frames: list[SoundscapeFrame],
    mixture_frames: list[SoundscapeFrame],
    support_threshold: float,
) -> list[EventRegion]:
    regions = smooth_and_merge_frames(frames)
    supported_regions: list[EventRegion] = []
    for region in regions:
        if region.family == "unknown":
            supported_regions.append(region)
            continue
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
            if overlap <= 0.05:
                continue
            scores = dict(mixture_frame.scores)
            if any(scores.get(name, 0.0) >= support_threshold for name in families):
                supported = True
                break
        if supported:
            supported_regions.append(region)
    return supported_regions
