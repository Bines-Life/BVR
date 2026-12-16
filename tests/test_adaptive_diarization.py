from __future__ import annotations

from threading import RLock

import numpy as np

from bvr.adaptive_diarization import (
    AdaptivePyannoteDiarizer,
    _ChunkSlot,
    _EmbeddedSlot,
)


def _backend() -> AdaptivePyannoteDiarizer:
    backend = object.__new__(AdaptivePyannoteDiarizer)
    backend.sample_rate = 16000
    backend.window_size = 160000
    backend.window_shift = 16000
    backend.receptive_field_shift = 270
    backend.receptive_field_size = 991
    backend.local_speaker_slots = 3
    backend.num_classes = 7
    backend.powerset_max_classes = 2
    backend.min_active_samples = 32000
    backend.max_speakers = 4
    backend.min_speaker_eigengap = 0.01
    backend.min_cluster_weight_ratio = 0.01
    backend.min_duration_on = 0.3
    backend.min_duration_off = 0.5
    backend.boundary_padding_seconds = 0.0
    backend._lock = RLock()
    backend.powerset_mapping = backend._build_powerset_mapping()
    return backend


def test_powerset_mapping_matches_pyannote_two_speaker_combinations() -> None:
    backend = _backend()

    mapping = backend._build_powerset_mapping()

    assert mapping.shape == (7, 3)
    assert mapping.dtype == np.uint8
    assert mapping[0].tolist() == [0, 0, 0]
    assert mapping[1:4].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert mapping[4:7].tolist() == [[1, 1, 0], [1, 0, 1], [0, 1, 1]]


def test_finalize_relabels_original_overlaps_into_anonymous_clusters() -> None:
    backend = _backend()
    raw = np.zeros((3, 589, 3), dtype=np.uint8)
    raw[:, :, 0] = 1
    raw[:, :, 1] = 1
    cluster_by_slot = {
        (0, 0): 0,
        (0, 1): 1,
        (1, 0): 0,
        (1, 1): 1,
        (2, 0): 0,
        (2, 1): 1,
    }

    labels = backend._finalize_raw_labels(raw, cluster_by_slot, 2, 160000)

    assert labels.shape[1] == 2
    assert np.any(labels[:, 0])
    assert np.any(labels[:, 1])
    assert np.all(labels[:80].sum(axis=1) == 2)


def test_segments_merge_short_gaps_and_preserve_silhouette_confidence() -> None:
    backend = _backend()
    labels = np.zeros((700, 2), dtype=bool)
    labels[0:50, 0] = True
    labels[60:100, 0] = True
    labels[200:260, 1] = True
    slot = _ChunkSlot(
        chunk=0,
        slot=0,
        spans=((0, 5000),),
        active_samples=5000,
    )
    embedded = [
        _EmbeddedSlot(slot=slot, embedding=np.array([1.0, 0.0], dtype=np.float32))
    ]

    segments, order = backend._segments_from_labels(
        labels,
        embedded,
        np.array([0], dtype=np.int64),
        np.array([0.6], dtype=np.float64),
    )

    assert order == (0, 1)
    assert len(segments) == 2
    assert segments[0].speaker == 0
    assert segments[0].confidence == 0.6
    assert segments[0].end - segments[0].start > 1.0
    assert segments[1].speaker == 1
    assert segments[1].confidence == -2.0


def test_process_recovers_two_speakers_from_chunk_slot_embeddings(monkeypatch) -> None:
    backend = _backend()
    raw = np.zeros((3, 589, 3), dtype=np.uint8)
    raw[:, :294, 0] = 1
    raw[:, 295:, 1] = 1
    embedded = []
    for chunk in range(3):
        for slot, vector in (
            (0, np.array([1.0, 0.0], dtype=np.float32)),
            (1, np.array([0.0, 1.0], dtype=np.float32)),
        ):
            embedded.append(
                _EmbeddedSlot(
                    slot=_ChunkSlot(
                        chunk=chunk,
                        slot=slot,
                        spans=((chunk * 16000, chunk * 16000 + 32000),),
                        active_samples=80000,
                    ),
                    embedding=vector,
                )
            )
    monkeypatch.setattr(backend, "_run_segmentation", lambda audio: raw)
    monkeypatch.setattr(backend, "_embed_slots", lambda audio, slots: embedded)

    result = backend.process(np.zeros(176000, dtype=np.float32))

    assert result.num_speakers == 2
    assert len(result.cluster_centroids) == 2
    assert {segment.speaker for segment in result.segments} == {0, 1}
    assert result.clustering is not None
    assert result.clustering["estimated"] is True
    assert result.clustering["num_speakers"] == 2
    assert result.clustering["backend"] == "chunk-slot-adaptive"
    assert result.clustering["chunk_slots"] == 6
    assert result.clustering["kept_embeddings"] == 6


def test_process_falls_back_to_local_slots_when_embeddings_unavailable(
    monkeypatch,
) -> None:
    backend = _backend()
    raw = np.zeros((2, 589, 3), dtype=np.uint8)
    raw[:, :, 0] = 1
    raw[:, :, 1] = 1
    monkeypatch.setattr(backend, "_run_segmentation", lambda audio: raw)
    monkeypatch.setattr(backend, "_embed_slots", lambda audio, slots: [])

    result = backend.process(np.zeros(16000, dtype=np.float32))

    assert result.num_speakers == 2
    assert result.clustering is not None
    assert result.clustering["fallback_reason"] == "no_ready_embeddings"
    assert all(segment.confidence == -2.0 for segment in result.segments)
