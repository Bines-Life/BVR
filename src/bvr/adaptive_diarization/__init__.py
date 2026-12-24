"""按 chunk 说话人嵌入做自适应 pyannote 说话人日志，这里是包入口喵。对外只暴露 `AdaptivePyannoteDiarizer`。"""

from .service import AdaptivePyannoteDiarizer

__all__ = ["AdaptivePyannoteDiarizer"]
