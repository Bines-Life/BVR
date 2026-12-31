"""基于 AudioSet 的语义门控：区分语音、音乐、动物与环境噪声喵。"""

from __future__ import annotations

import csv
import threading
from math import lcm
from pathlib import Path

import numpy as np
import sherpa_onnx

from ._audio_clock import minimum_tagger_samples
from .audio import _sample_rate
from .config import EngineConfig
from .errors import ModelError
from .types import SemanticAssessment, SemanticEvent

# 视为「人声」的 AudioSet 标签，命中这些就计入 speech 概率吖。
_SPEECH_LABELS = {
    "speech",
    "male speech, man speaking",
    "female speech, woman speaking",
    "child speech, kid speaking",
    "conversation",
    "narration, monologue",
    "whispering",
    "speech synthesizer",
}

# 合成语音的概率单独记录下来，后面可以当作不可信人声处理。
_SYNTHETIC_SPEECH = "speech synthesizer"

# 中性标签既不算语音也不算干扰，比如静音本身。
_NEUTRAL_LABELS = {
    "silence",
}

# 场景前缀标签（室内/室外环境底噪）同样按中性处理，不当作干扰。
_SCENE_PREFIXES = (
    "inside,",
    "outside,",
)


def _is_neutral(label: str) -> bool:
    """判断标签是否属于中性类别，中性标签不参与干扰评分喵。"""
    lowered = label.casefold().strip()
    return lowered in _NEUTRAL_LABELS or lowered.startswith(_SCENE_PREFIXES)


def classify_probabilities(
    probabilities: dict[str, float], *, limit: int = 5
) -> SemanticAssessment:
    """把原始 AudioSet 标签分数整理成语音与干扰两类评估结果喵。

    概率会先裁剪到 [0, 1]；语音类写成 ``speech_events``，其余非中性标签写成
    ``interference_events``，都按概率从高到低最多保留 ``limit`` 个。顶层分数
    取对应类别的第一名，没有则记 0.0。
    """
    speech: list[SemanticEvent] = []
    interference: list[SemanticEvent] = []
    for label, value in probabilities.items():
        probability = float(np.clip(value, 0.0, 1.0))
        key = label.casefold().strip()
        if key in _SPEECH_LABELS:
            speech.append(SemanticEvent(label=label, probability=probability))
        elif not _is_neutral(label):
            interference.append(SemanticEvent(label=label, probability=probability))
    speech.sort(key=lambda event: event.probability, reverse=True)
    interference.sort(key=lambda event: event.probability, reverse=True)
    # 注意这里用的是原始大小写键 "Speech synthesizer"，不是 _SYNTHETIC_SPEECH 的小写形式。
    synthetic = float(probabilities.get("Speech synthesizer", 0.0))
    return SemanticAssessment(
        speech_probability=speech[0].probability if speech else 0.0,
        interference_probability=interference[0].probability if interference else 0.0,
        synthetic_probability=float(np.clip(synthetic, 0.0, 1.0)),
        speech_events=tuple(speech[:limit]),
        interference_events=tuple(interference[:limit]),
    )


def _resample_for_tagger(audio: np.ndarray, rate: int) -> np.ndarray:
    """只处理原生标签器时钟无法表示的采样率，保留源时间轴。"""
    try:
        import av
    except (ImportError, OSError) as exc:  # pragma: no cover
        raise ModelError("需要 PyAV 才能转换此采样率") from exc

    # 这些采样率与 16 kHz 最小公倍数过大。按源采样率设计多相滤波器时，
    # 一段 85 ms 的录音也可能需要超过 1 GiB 内存。这里固定 32 个插值相位。
    target = 16000
    length = (len(audio) * target + rate - 1) // rate
    block = 131072
    try:
        converter = av.AudioResampler(
            format="flt",
            layout="mono",
            rate=target,
            threads=1,
            options={"phase_shift": "5", "linear_interp": "1"},
        )
        parts: list[np.ndarray] = []
        for start in range(0, len(audio), block):
            chunk = np.ascontiguousarray(audio[start : start + block], dtype=np.float32)
            if start + len(chunk) == len(audio):
                # swresample 在结尾可能少于向上取整的样本数。多送一个输出采样
                # 时长的静音，取回尾部滤波结果后只保留真实输入对应的采样。
                chunk = np.pad(chunk, (0, (rate + target - 1) // target))
            frame = av.AudioFrame.from_ndarray(chunk[None], format="flt", layout="mono")
            frame.sample_rate = rate
            parts.extend(f.to_ndarray()[0] for f in converter.resample(frame))
        parts.extend(f.to_ndarray()[0] for f in converter.resample(None))
    except (av.FFmpegError, OSError, ValueError) as exc:
        raise ModelError("音效标签器输入重采样失败") from exc
    if sum(len(part) for part in parts) < length:
        raise ModelError("音效标签器输入重采样结果不完整")
    return np.concatenate(parts)[:length]


class SemanticAssessor:
    """本地 AudioSet 打标器，作为 VAD 之后的第二道防线喵。"""

    def __init__(
        self,
        model_path: Path | str,
        labels_path: Path | str,
        config: EngineConfig,
    ):
        """加载打标模型与标签表，标签表为空或文件缺失都会报错喵。"""
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        if not self.model_path.is_file():
            raise ModelError(f"音效标签模型不存在：{self.model_path}")
        if not self.labels_path.is_file():
            raise ModelError(f"音效标签表不存在：{self.labels_path}")
        # utf-8-sig 用来吃掉 CSV 开头可能存在的 BOM，不然第一个标签会带怪字符。
        with self.labels_path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        labels = [row["display_name"].strip().strip('"') for row in rows]
        if not labels:
            raise ModelError("音效标签表为空")
        self._label_count = len(labels)
        tagger_config = sherpa_onnx.AudioTaggingConfig(
            model=sherpa_onnx.AudioTaggingModelConfig(
                zipformer=sherpa_onnx.OfflineZipformerAudioTaggingModelConfig(
                    model=str(self.model_path)
                ),
                num_threads=config.num_threads,
                provider=config.provider,
                debug=False,
            ),
            labels=str(self.labels_path),
            # top_k 设为标签总数，才能拿全所有类的概率而不是只看前几名。
            top_k=self._label_count,
        )
        if not tagger_config.validate():
            raise ModelError("音效标签模型配置无效")
        self._tagger = sherpa_onnx.AudioTagging(tagger_config)
        self._lock = threading.RLock()

    def assess(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> SemanticAssessment:
        """跑一遍打标并返回语义评估；完全没有结果时返回默认空评估喵。"""
        probabilities = self.probabilities(samples, sample_rate)
        if not probabilities:
            return SemanticAssessment()
        return classify_probabilities(probabilities)

    def speech_probability(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> float:
        """只计算语音类最高分，保持与 assess() 相同的空结果默认值。"""
        score = self._speech_probability_or_none(samples, sample_rate)
        return 0.0 if score is None else score

    def _speech_probability_or_none(
        self, samples: np.ndarray, sample_rate: int
    ) -> float | None:
        """一次推理即可区分没有标签和有标签但语音分为零。"""
        values = self.probabilities(samples, sample_rate)
        if not values:
            return None
        return max(
            (
                float(np.clip(p, 0.0, 1.0))
                for label, p in values.items()
                if label.casefold().strip() in _SPEECH_LABELS
            ),
            default=0.0,
        )

    def probabilities(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> dict[str, float]:
        """音频不足锁定标签模型的一窗时不产生证据，避免把补零当作实际事件。"""
        sample_rate = _sample_rate(sample_rate)
        audio = np.asarray(samples)
        if audio.ndim != 1:
            raise ValueError("AudioSet 需要一维单声道采样")
        if len(audio) < minimum_tagger_samples(sample_rate):
            return {}
        # sherpa-onnx 使用 int32 表示原采样率与 16 kHz 的最小公倍数。
        if lcm(sample_rate, 16000) > np.iinfo(np.int32).max:
            audio = _resample_for_tagger(audio, sample_rate)
            sample_rate = 16000
        else:
            audio = np.ascontiguousarray(audio, dtype=np.float32)
        with self._lock:
            stream = self._tagger.create_stream()
            stream.accept_waveform(float(sample_rate), audio.tolist())
            events = self._tagger.compute(stream, self._label_count)
        return {event.name: float(event.prob) for event in events}
