"""Result types returned by speaker clustering and prototype matching."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpeakerClusteringResult:
    """Result of clustering segment embeddings without registered identities."""

    labels: tuple[int, ...]
    centroids: tuple[np.ndarray, ...]
    num_speakers: int
    silhouette: float
    selection_score: float
    point_silhouettes: tuple[float, ...]
    candidate_scores: tuple[tuple[int, float], ...]
    estimated: bool
    method: str
    eigengap: float | None = None
    alternative_scores: tuple[tuple[str, float], ...] = ()
    candidate_speaker_counts: tuple[int, ...] = ()

    def summary(self) -> dict[str, object]:
        return {
            "num_speakers": self.num_speakers,
            "silhouette": round(float(self.silhouette), 6),
            "selection_score": round(float(self.selection_score), 6),
            "candidate_scores": [
                {
                    "speakers": int(count),
                    "selection_score": round(float(score), 6),
                }
                for count, score in self.candidate_scores
            ],
            "estimated": self.estimated,
            "method": self.method,
            "eigengap": (
                round(float(self.eigengap), 6) if self.eigengap is not None else None
            ),
            "alternative_scores": [
                {"method": name, "silhouette": round(float(score), 6)}
                for name, score in self.alternative_scores
            ],
            "candidate_speaker_counts": list(self.candidate_speaker_counts),
        }


@dataclass(frozen=True)
class PrototypeMatch:
    """Best and runner-up similarity for an embedding against prototypes."""

    index: int
    similarity: float
    competitor_index: int | None
    competitor_similarity: float | None
    margin: float | None
