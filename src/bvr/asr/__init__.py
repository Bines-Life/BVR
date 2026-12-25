"""面向音频缓冲区和已对齐 BVR 工程的离线 ASR 喵。导出转写器、流式接口和基础时间类型。"""

from ..timeline import TimedToken, Utterance
from .service import Transcriber
from .stream import SpeechActivity, SpeechSpan, TranscriptionStream

__all__ = [
    "SpeechActivity",
    "SpeechSpan",
    "TimedToken",
    "Transcriber",
    "TranscriptionStream",
    "Utterance",
]
