"""AudioSet semantic gating for speech versus music, animals, and noise."""

from __future__ import annotations

import csv
import threading
from pathlib import Path

import numpy as np
import sherpa_onnx

from .config import EngineConfig
from .errors import ModelError
from .types import SemanticAssessment, SemanticEvent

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

_SYNTHETIC_SPEECH = "speech synthesizer"

_NEUTRAL_LABELS = {
    "silence",
}

_SCENE_PREFIXES = (
    "inside,",
    "outside,",
)


def _is_neutral(label: str) -> bool:
    lowered = label.casefold().strip()
    return lowered in _NEUTRAL_LABELS or lowered.startswith(_SCENE_PREFIXES)


def classify_probabilities(
    probabilities: dict[str, float], *, limit: int = 5
) -> SemanticAssessment:
    """Convert raw AudioSet label scores into speech and interference scores."""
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
    synthetic = float(probabilities.get("Speech synthesizer", 0.0))
    return SemanticAssessment(
        speech_probability=speech[0].probability if speech else 0.0,
        interference_probability=interference[0].probability if interference else 0.0,
        synthetic_probability=float(np.clip(synthetic, 0.0, 1.0)),
        speech_events=tuple(speech[:limit]),
        interference_events=tuple(interference[:limit]),
    )


class SemanticAssessor:
    """Local AudioSet tagger used as a second line of defense after VAD."""

    def __init__(
        self,
        model_path: Path | str,
        labels_path: Path | str,
        config: EngineConfig,
    ):
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        if not self.model_path.is_file():
            raise ModelError(f"音效标签模型不存在：{self.model_path}")
        if not self.labels_path.is_file():
            raise ModelError(f"音效标签表不存在：{self.labels_path}")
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
            top_k=self._label_count,
        )
        if not tagger_config.validate():
            raise ModelError("音效标签模型配置无效")
        self._tagger = sherpa_onnx.AudioTagging(tagger_config)
        self._lock = threading.RLock()

    def assess(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> SemanticAssessment:
        probabilities = self.probabilities(samples, sample_rate)
        if not probabilities:
            return SemanticAssessment()
        return classify_probabilities(probabilities)

    def probabilities(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> dict[str, float]:
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if len(audio) == 0:
            return {}
        with self._lock:
            stream = self._tagger.create_stream()
            stream.accept_waveform(float(sample_rate), audio.tolist())
            events = self._tagger.compute(stream, self._label_count)
        return {event.name: float(event.prob) for event in events}
