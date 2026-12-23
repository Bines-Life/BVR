"""Reusable CPU recognizer for mono, sample-aligned speech windows."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import sherpa_onnx

from ..audio import AudioInput, load_audio
from ..config import EngineConfig
from ..errors import ModelError
from ..models import ensure_asr_models
from ..models.manifest import SENSE_VOICE_MODEL, SENSE_VOICE_TOKENS, SILERO_VAD_MODEL
from ..timeline import TimedToken, TimelineClip, Utterance
from ..vad import SileroSegmenter
from .project import write_project_transcript
from .stream import TranscriptionStream

LANGUAGES = ("auto", "zh", "en", "yue", "ja", "ko")
RATE = 16000


def _normalize_pcm(pcm: np.ndarray) -> np.ndarray:
    if not np.issubdtype(pcm.dtype, np.integer):
        return pcm
    scale = float(2 ** (np.iinfo(pcm.dtype).bits - 1))
    normalized = pcm.astype(np.float32) / scale
    if np.issubdtype(pcm.dtype, np.unsignedinteger):
        normalized -= 1.0
    return normalized


def _windows(
    samples: np.ndarray, regions: Iterable[tuple[int, int]]
) -> Iterator[tuple[int, int]]:
    """Merge close regions, retain inter-word pauses and bound each inference."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(regions):
        start, end = max(0, start), min(len(samples), end)
        if end <= start:
            continue
        if merged and start - merged[-1][1] <= RATE * 300 // 1000:
            merged[-1] = merged[-1][0], max(merged[-1][1], end)
        else:
            merged.append((start, end))
    padding = RATE // 10
    for start, end in merged:
        start, end = max(0, start - padding), min(len(samples), end + padding)
        while end - start > 30 * RATE:
            # Cut in the quietest 20 ms frame of the last five seconds.
            tail = start + 25 * RATE
            frames = samples[tail : start + 30 * RATE].reshape(-1, RATE // 50)
            power = np.mean(np.square(frames), axis=1)
            cut = tail + int(np.argmin(power)) * (RATE // 50) + RATE // 100
            yield start, cut
            start = cut
        yield start, end


class Transcriber:
    """Load SenseVoiceSmall and Silero once; all public times are milliseconds."""

    def __init__(
        self,
        *,
        models_dir: Path | str | None = None,
        auto_download: bool = True,
        language: str = "auto",
        num_threads: int = 4,
    ) -> None:
        if language not in LANGUAGES:
            raise ValueError(f"不支持的 ASR 语种：{language}")
        config = EngineConfig(num_threads=num_threads, max_speech_seconds=30)
        root = ensure_asr_models(models_dir, download=auto_download)
        self.language = language
        self._vad = SileroSegmenter(root / SILERO_VAD_MODEL.filename, config)
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(root / SENSE_VOICE_MODEL.filename),
            tokens=str(root / SENSE_VOICE_TOKENS.filename),
            num_threads=num_threads,
            provider="cpu",
            language=language,
            use_itn=False,
        )
        self._lock = Lock()

    def transcribe(
        self,
        source: AudioInput,
        *,
        track_id: str = "speech",
        speaker_id: str | None = None,
        offset_ms: int = 0,
        clips: Iterable[TimelineClip] | None = None,
    ) -> tuple[Utterance, ...]:
        """Transcribe one track. Clips are local; offset_ms locates it on the master.

        Input may be a file, encoded bytes or (PCM, rate). Floating-point PCM
        is normalized to [-1, 1]; signed/unsigned integer PCM uses its full scale.
        Without supplied clips, Silero detects the speech regions.
        """
        if not isinstance(offset_ms, int) or offset_ms < 0:
            raise ValueError("offset_ms 必须是非负整数")
        if (
            isinstance(source, tuple)
            and len(source) == 2
            and isinstance(source[0], np.ndarray)
        ):
            source = (_normalize_pcm(source[0]), source[1])
        audio = load_audio(source, target_rate=RATE)
        if clips is None:
            regions = [
                (s.start_sample, s.end_sample)
                for s in self._vad.segments(audio.samples)
            ]
        else:
            regions = [(c.start_ms * 16, c.end_ms * 16) for c in clips]
        utterances = []
        # The final resampled frame can extend fractionally beyond the master.
        duration = audio.source_duration_seconds
        recording_end_ms = offset_ms + round(
            1000 * (audio.duration_seconds if duration is None else duration)
        )
        for start, end in _windows(audio.samples, regions):
            caption = self._decode(
                audio.samples[start:end],
                start,
                offset_ms,
                track_id,
                speaker_id,
                recording_end_ms=recording_end_ms,
            )
            if caption is not None:
                utterances.append(caption)
        return tuple(utterances)

    def _decode(
        self,
        samples: np.ndarray,
        start_sample: int,
        offset_ms: int,
        track_id: str,
        speaker_id: str | None,
        *,
        recording_end_ms: int | None = None,
    ) -> Utterance | None:
        if len(samples) < RATE // 40 or not np.any(samples):
            return None
        with self._lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(RATE, samples)
            self._recognizer.decode_stream(stream)
            result = stream.result
        text = result.text.strip()
        if not text:
            return None
        start_ms = offset_ms + round(start_sample * 1000 / RATE)
        end_ms = offset_ms + round((start_sample + len(samples)) * 1000 / RATE)
        if recording_end_ms is not None:
            end_ms = min(end_ms, recording_end_ms)
        if len(result.tokens) != len(result.timestamps):
            raise ModelError("SenseVoice 返回的 token 与时间戳数量不一致")
        tokens = []
        for token, t in zip(result.tokens, result.timestamps, strict=True):
            time_ms = offset_ms + round(1000 * (start_sample / RATE + t))
            tokens.append(TimedToken(token, min(end_ms, max(start_ms, time_ms))))
        language = result.lang.removeprefix("<|").removesuffix("|>") or None
        return Utterance(
            track_id, speaker_id, start_ms, end_ms, text, language, tuple(tokens)
        )

    def open_stream(
        self,
        *,
        track_id: str = "speech",
        speaker_id: str | None = None,
        offset_ms: int = 0,
    ) -> TranscriptionStream:
        """Start one 16 kHz mono PCM stream; emit finalized speech at endpoints."""
        if not isinstance(offset_ms, int) or offset_ms < 0:
            raise ValueError("offset_ms 必须是非负整数")

        def decode(samples: np.ndarray, start: int) -> Utterance | None:
            return self._decode(samples, start, offset_ms, track_id, speaker_id)

        return TranscriptionStream(self._vad.new_detector(), decode)

    def transcribe_project(self, project: Path | str) -> dict[str, Any]:
        """Return the enriched timeline and write timeline.asr.json beside its source."""
        return write_project_transcript(self, Path(project).expanduser())
