"""自适应 diarization 后端的单元测试：powerset 映射、chunk-slot 聚类和降级路径喵。"""

from __future__ import annotations

import inspect
from threading import RLock
from types import SimpleNamespace

import numpy as np

from bvr.adaptive_diarization import AdaptivePyannoteDiarizer
from bvr.adaptive_diarization.types import _ChunkSlot, _EmbeddedSlot


def _backend() -> AdaptivePyannoteDiarizer:
    """绕开真实模型初始化，手工拼一个字段齐全的后端实例给各用例用喵。"""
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
    # powerset_mapping 依赖上面的 num_classes / powerset_max_classes，得最后建。
    backend.powerset_mapping = backend._build_powerset_mapping()
    return backend


def test_powerset_mapping_matches_pyannote_two_speaker_combinations() -> None:
    """验证 7 类 powerset 映射的顺序与 pyannote 的两说话人组合一致。"""
    backend = _backend()

    mapping = backend._build_powerset_mapping()

    assert mapping.shape == (7, 3)
    assert mapping.dtype == np.uint8
    # 第 0 行是静音，1～3 行是三个槽位各自单独说话，4～6 行是两两同时说话喵。
    assert mapping[0].tolist() == [0, 0, 0]
    assert mapping[1:4].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert mapping[4:7].tolist() == [[1, 1, 0], [1, 0, 1], [0, 1, 1]]


def test_default_batch_size_runs_segmentation_one_window_at_a_time() -> None:
    """分段模型默认 batch=1，避免长音频的中间激活随批大小膨胀喵。"""
    signature = inspect.signature(AdaptivePyannoteDiarizer.__init__)
    assert signature.parameters["batch_size"].default == 1
    backend = _backend()
    batch_lengths: list[int] = []

    def label_windows(windows: np.ndarray) -> np.ndarray:
        """记录每次推理的批大小，并返回形状合法的全零标签。"""
        batch_lengths.append(len(windows))
        return np.zeros((len(windows), 4, backend.local_speaker_slots), dtype=np.uint8)

    backend._label_windows = label_windows
    labels = backend._run_segmentation(np.zeros(200_000, dtype=np.float32))

    assert batch_lengths == [1, 1, 1, 1]
    assert labels.shape == (4, 4, 3)


def test_finalize_relabels_original_overlaps_into_anonymous_clusters() -> None:
    """验证原始重叠标签会按槽位到簇的映射改写成匿名簇编号，且前段保持两人重叠。"""
    backend = _backend()
    # 3 个 chunk、每个 589 帧、3 个局部槽位；前两个槽位整段都为真，即全程重叠喵。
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
    # 前 80 帧对应窗口开头，两个簇都必须亮着，重叠不能被合并成一个喵。
    assert np.all(labels[:80].sum(axis=1) == 2)


def test_segments_merge_short_gaps_and_preserve_silhouette_confidence() -> None:
    """验证短间隙会被合并成一段，且每段的置信度沿用聚类时的轮廓系数喵。"""
    backend = _backend()
    # 700 帧里 0 号说到 50 帧、歇 10 帧又说到 100 帧；1 号只在 200～260 帧出现。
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
    # 中间 10 帧的间隙被填平，整段长度超过 1 秒喵。
    assert segments[0].end - segments[0].start > 1.0
    assert segments[1].speaker == 1
    # 1 号没有对应的嵌入槽，轮廓系数取兜底值 -2.0。
    assert segments[1].confidence == -2.0


def test_process_recovers_two_speakers_from_chunk_slot_embeddings(monkeypatch) -> None:
    """验证 `process` 能靠 chunk-slot 嵌入聚出两个人，并输出完整的聚类元信息。"""
    backend = _backend()
    # 每个 chunk 前三成是 0 号槽、其余是 1 号槽，两段互不重叠喵。
    raw = np.zeros((3, 589, 3), dtype=np.uint8)
    raw[:, :294, 0] = 1
    raw[:, 295:, 1] = 1
    embedded = []
    # 3 个 chunk 各给两个槽位，向量分别指向两个正交方向，共 6 条嵌入。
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
    # 分段和嵌入都换成桩函数，免得去碰真模型。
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
    """验证只在重叠里露面的局部说话人也会被嵌入并保留成独立发言人。"""
    backend = _backend()
    raw = np.zeros((3, 589, 3), dtype=np.uint8)
    raw[0, 0:100, 0] = 1
    raw[0, 100:300, 1] = 1
    # 这个局部说话人只在槽位 1 已经在说话时才出现，即 overlap_only。
    raw[0, 180:260, 2] = 1
    raw[1:] = raw[0]

    slots = backend._build_slots(raw, 176000)
    by_slot = {(item.chunk, item.slot): item for item in slots}

    assert len(by_slot) == 9
    # 槽位 1 有自己的 solo 段，不算纯重叠；槽位 2 只有重叠段，没有 solo_spans 喵。
    assert by_slot[(0, 1)].solo_spans and not by_slot[(0, 1)].overlap_only
    assert by_slot[(0, 2)].overlap_only is True
    assert by_slot[(0, 2)].spans and by_slot[(0, 2)].solo_spans == ()
    assert by_slot[(0, 2)].active_samples > 0

    monkeypatch.setattr(backend, "_run_segmentation", lambda audio: raw)
    # 三个槽位的向量两两近似正交，聚类必须把它们分成三个人。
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
    """验证证据时长偏短的独立说话人也能参与人数估计，不会被权重阈值踢掉。"""
    backend = _backend()
    # 前两个方向各 4 条，第三个方向只有 1 条，代表那个短发言的人喵。
    vectors = (
        [np.eye(3, dtype=np.float32)[0]] * 4
        + [np.eye(3, dtype=np.float32)[1]] * 4
        + [np.eye(3, dtype=np.float32)[2]]
    )
    # 最后一个人只有 1.875 秒证据，低于旧版 20% 门槛（2 秒）的算法会漏掉他。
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
    """验证短而干净的槽位只会被重新指派，不会自己另起一个新簇喵。"""
    backend = _backend()
    long_vector = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    short_vector = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    # 两条 5 秒的干净长槽位先把簇建起来，它们是聚类的主要证据。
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
    # 再塞一条只有 10000 采样点、方向完全不同的短槽位，它不该开新簇喵。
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
    # 被重新指派的短槽位轮廓系数固定记为 -3.0。
    assert silhouettes[-1] == -3.0

    # 只剩两条短槽位时同样不能开新簇，只能归到已有的一类里。
    short_only = embedded[1:]
    clustered, assignments, silhouettes, kept = backend._cluster_slots(short_only)
    assert clustered.num_speakers == 1
    assert kept == 1
    assert assignments.tolist() == [0, 0]
    assert silhouettes[-1] == -3.0


def test_reassigned_short_slot_uses_available_centroid_in_same_chunk() -> None:
    """验证重新指派的短槽位会挑同一 chunk 里已有的质心，而不是乱归喵。"""
    backend = _backend()
    first = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    second = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    # 前两条长槽位建出簇 0 和簇 1；chunk 0 里的短槽位虽然偏长，但 chunk 0 有簇 0 的质心。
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
    """验证全零和饱和到溢出的嵌入向量会被丢掉，只留下正常的那条喵。"""
    class FakeEmbedder:
        """假嵌入器：按顺序吐出零向量、溢出向量和一条正常向量。"""

        def __init__(self) -> None:
            """准备三条预设输出并把读取下标归零。"""
            self.vectors = [
                np.zeros(3, dtype=np.float32),
                np.full(3, 3.4e38, dtype=np.float32),
                np.array([1.0, 2.0, 3.0], dtype=np.float32),
            ]
            self.index = 0

        def create_stream(self) -> object:
            """返回一个什么都不做、只满足接口形状的流对象。"""
            return SimpleNamespace(
                accept_waveform=lambda *args: None,
                input_finished=lambda: None,
            )

        def is_ready(self, stream: object) -> bool:
            """假装流随时都是就绪状态。"""
            return True

        def compute(self, stream: object) -> np.ndarray:
            """每次计算取一条预设向量，下标往后挪一位。"""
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

    # 只有第 3 个槽位（chunk == 2）的向量是正常的，另外两条都该被过滤喵。
    assert len(embedded) == 1
    assert embedded[0].slot.chunk == 2
    assert np.array_equal(embedded[0].embedding, np.array([1.0, 2.0, 3.0]))


def test_process_falls_back_to_local_slots_when_embeddings_unavailable(
    monkeypatch,
) -> None:
    """验证嵌入全拿不到时退回到局部槽位计数，并且置信度统一是 -2.0 喵。"""
    backend = _backend()
    raw = np.zeros((2, 589, 3), dtype=np.uint8)
    raw[:, :, 0] = 1
    raw[:, :, 1] = 1
    monkeypatch.setattr(backend, "_run_segmentation", lambda audio: raw)
    # 让嵌入环节返回空列表，逼它走 fallback 分支。
    monkeypatch.setattr(backend, "_embed_slots", lambda audio, slots: [])

    result = backend.process(np.zeros(16000, dtype=np.float32))

    assert result.num_speakers == 2
    assert result.clustering is not None
    assert result.clustering["fallback_reason"] == "no_ready_embeddings"
    assert all(segment.confidence == -2.0 for segment in result.segments)
