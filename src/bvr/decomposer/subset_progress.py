"""在四、五人复核的多次分离之间报告忙碌，保留回调本身的异常。"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypedDict

from .context import _DecomposerContext

Pulse = Callable[[str], None]


class _PulseOptions(TypedDict, total=False):
    pulse: Pulse


class _PulseFailure(Exception):
    """区分回调中断和可降级的分离器错误。"""

    def __init__(self, error: Exception) -> None:
        self.error = error


def pulse_options(engine: _DecomposerContext) -> _PulseOptions:
    tracker = getattr(engine, "_progress_tracker", None)
    if tracker is None:
        return {}

    def pulse(detail: str) -> None:
        try:
            # 同一组的多次推理文案相同，每次都要让宿主有机会取消。
            tracker.update("speech", None, detail=detail, force=True)
        except Exception as exc:
            raise _PulseFailure(exc) from exc

    return {"pulse": pulse}
