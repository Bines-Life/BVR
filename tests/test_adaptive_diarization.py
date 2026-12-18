from __future__ import annotations

from threading import RLock
from types import SimpleNamespace

import numpy as np

from bvr.adaptive_diarization import AdaptivePyannoteDiarizer
from bvr.adaptive_diarization.types import _ChunkSlot, _EmbeddedSlot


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
    backend.max_speakers = 4
    backend.min_speaker_eigengap = 0.01
    backend.min_cluster_weight_ratio = 0.03
    backend.min_solo_evidence_seconds = 1.0
    backend.min_solo_evidence_samples = 16000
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
    assert result.reliable_segments == result.segments


def test_overlap_only_slot_is_embedded_and_retained_as_a_speaker(
    monkeypatch,
) -> None:
    backend = _backend()
    raw = np.zeros((3, 589, 3), dtype=np.uint8)
    raw[0, 0:100, 0] = 1
    raw[0, 100:300, 1] = 1
    # This local speaker appears only while slot 1 is already speaking.
    raw[0, 180:260, 2] = 1
    raw[1:] = raw[0]

    slots = backend._build_slots(raw, 176000)
    by_slot = {(item.chunk, item.slot): item for item in slots}

    assert len(by_slot) == 9
    assert by_slot[(0, 1)].solo_spans and not by_slot[(0, 1)].overlap_only
    assert by_slot[(0, 2)].overlap_only is True
    assert by_slot[(0, 2)].spans and by_slot[(0, 2)].solo_spans == ()
    assert by_slot[(0, 2)].active_samples > 0

    monkeypatch.setattr(backend, "_run_segmentation", lambda audio: raw)
    vectors = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.1, 0.9, 0.2],
            [0.2, 0.1, 0.8],
        ],
        dtype=np.float32,
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    monkeypatch.setattr(
        backend,
        "_embed_slots",
        lambda audio, items: [
            _EmbeddedSlot(
                slot=item,
                embedding=vectors[item.slot],
            )
            for item in items
        ],
    )

    result = backend.process(np.zeros(176000, dtype=np.float32))

    assert result.num_speakers == 3
    assert {segment.speaker for segment in result.segments} == {0, 1, 2}
    assert result.clustering is not None
    assert result.clustering["overlap_only_embeddings"] == 3
    assert result.clustering["solo_embeddings"] == 6


def test_short_distinct_speaker_participates_in_count_estimation() -> None:
    backend = _backend()
    vectors = (
        [np.eye(3, dtype=np.float32)[0]] * 4
        + [np.eye(3, dtype=np.float32)[1]] * 4
        + [np.eye(3, dtype=np.float32)[2]]
    )
    # The last speaker has 1.875 s of evidence, below the old 20% (2 s) bar.
    active_samples = [50000] * 8 + [30000]
    embedded = [
        _EmbeddedSlot(
            slot=_ChunkSlot(
                chunk=index,
                slot=index,
                spans=((0, active),),
                active_samples=active,
            ),
            embedding=vector,
        )
        for index, (vector, active) in enumerate(zip(vectors, active_samples))
    ]

    clustered, assignments, _, kept = backend._cluster_slots(embedded)

    assert kept == 9
    assert clustered.num_speakers == 3
    assert assignments[-1] == 2
    assert set(assignments.tolist()) == {0, 1, 2}


def test_short_clean_slots_reassign_without_seeding_clusters() -> None:
    backend = _backend()
    long_vector = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    short_vector = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    embedded = [
        _EmbeddedSlot(
            slot=_ChunkSlot(
                chunk=index,
                slot=0,
                spans=((0, 50000),),
                active_samples=50000,
                solo_samples=50000,
            ),
            embedding=long_vector,
        )
        for index in range(2)
    ]
    embedded.append(
        _EmbeddedSlot(
            slot=_ChunkSlot(
                chunk=2,
                slot=1,
                spans=((0, 10000),),
                active_samples=10000,
                solo_samples=10000,
            ),
            embedding=short_vector,
        )
    )

    clustered, assignments, silhouettes, kept = backend._cluster_slots(embedded)

    assert clustered.num_speakers == 1
    assert kept == 2
    assert assignments.tolist() == [0, 0, 0]
    assert silhouettes[-1] == -3.0

    short_only = embedded[1:]
    clustered, assignments, silhouettes, kept = backend._cluster_slots(short_only)
    assert clustered.num_speakers == 1
    assert kept == 1
    assert assignments.tolist() == [0, 0]
    assert silhouettes[-1] == -3.0


def test_reassigned_short_slot_uses_available_centroid_in_same_chunk() -> None:
    backend = _backend()
    first = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    second = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    embedded = [
        _EmbeddedSlot(
            slot=_ChunkSlot(
                chunk=0,
                slot=0,
                spans=((0, 50000),),
                active_samples=50000,
                solo_samples=50000,
            ),
            embedding=first,
        ),
        _EmbeddedSlot(
            slot=_ChunkSlot(
                chunk=1,
                slot=0,
                spans=((0, 50000),),
                active_samples=50000,
                solo_samples=50000,
            ),
            embedding=first,
        ),
        _EmbeddedSlot(
            slot=_ChunkSlot(
                chunk=1,
                slot=1,
                spans=((0, 50000),),
                active_samples=50000,
                solo_samples=50000,
            ),
            embedding=second,
        ),
        _EmbeddedSlot(
            slot=_ChunkSlot(
                chunk=0,
                slot=1,
                spans=((0, 10000),),
                active_samples=10000,
                solo_samples=10000,
            ),
            embedding=np.array([0.95, 0.05, 0.0], dtype=np.float32),
        ),
    ]

    clustered, assignments, silhouettes, kept = backend._cluster_slots(embedded)

    assert clustered.num_speakers == 2
    assert kept == 3
    assert assignments[3] == 1
    assert silhouettes[3] == -3.0


def test_embed_slots_skips_zero_and_saturated_vectors() -> None:
    class FakeEmbedder:
        def __init__(self) -> None:
            self.vectors = [
                np.zeros(3, dtype=np.float32),
                np.full(3, 3.4e38, dtype=np.float32),
                np.array([1.0, 2.0, 3.0], dtype=np.float32),
            ]
            self.index = 0

        def create_stream(self) -> object:
            return SimpleNamespace(
                accept_waveform=lambda *args: None,
                input_finished=lambda: None,
            )

        def is_ready(self, stream: object) -> bool:
            return True

        def compute(self, stream: object) -> np.ndarray:
            vector = self.vectors[self.index]
            self.index += 1
            return vector

    backend = _backend()
    backend.embedding_dim = 3
    backend._embedder = FakeEmbedder()
    slots = [
        _ChunkSlot(
            chunk=index,
            slot=0,
            spans=((0, 10),),
            active_samples=10,
        )
        for index in range(3)
    ]

    embedded = backend._embed_slots(np.zeros(10, dtype=np.float32), slots)

    assert len(embedded) == 1
    assert embedded[0].slot.chunk == 2
    assert np.array_equal(embedded[0].embedding, np.array([1.0, 2.0, 3.0]))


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
