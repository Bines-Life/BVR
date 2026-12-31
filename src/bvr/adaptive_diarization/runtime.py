"""分段模型初始化、批量推理与 chunk 元数据解析喵。模型加载的脏活都在这。"""

from __future__ import annotations

import itertools
import threading
from pathlib import Path

import numpy as np

from ..errors import ModelError
from .backends import _build_embedding_extractor, _create_onnx_session
from .state import _AdaptiveState


class _SegmentationWindows:
    """共享分段模型的窗口推理和活动时钟，不创建声纹模型或聚类器。"""

    def __init__(
        self,
        model: Path | bytes,
        *,
        num_threads: int,
        provider: str,
        expected_frames: int | None = None,
        expected_metadata: dict[str, str] | None = None,
    ):
        self._expected_frames = expected_frames
        # 可重入锁：process 持锁后会再次调用同类的分段方法，普通 Lock 会自锁。
        self._lock = threading.RLock()

        self._session = _create_onnx_session(
            model,
            num_threads=num_threads,
            provider=provider,
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        metadata = self._session.get_modelmeta().custom_metadata_map
        if expected_metadata is not None and any(
            metadata.get(k) != v for k, v in expected_metadata.items()
        ):
            raise ModelError("分段模型的局部活动参数不符")
        # 采样率以模型自带元数据为准，目前只支持 16 kHz 的模型喵。
        self.sample_rate = int(metadata.get("sample_rate", "16000"))
        if self.sample_rate != 16000:
            raise ModelError(
                f"自适应日志当前仅支持 16000 Hz 分段模型，收到 {self.sample_rate}"
            )
        self.window_size = int(metadata.get("window_size", "0"))
        self.receptive_field_shift = int(metadata.get("receptive_field_shift", "0"))
        self.receptive_field_size = int(metadata.get("receptive_field_size", "0"))
        self.local_speaker_slots = int(metadata.get("num_speakers", "0"))
        self.num_classes = int(metadata.get("num_classes", "0"))
        self.powerset_max_classes = int(metadata.get("powerset_max_classes", "0"))
        # 这些字段缺一个都没法切窗或解码，powerset 只支持 1 或 2 阶。
        if (
            self.window_size <= 0
            or self.receptive_field_shift <= 0
            or self.receptive_field_size <= 0
            or self.local_speaker_slots <= 0
            or self.powerset_max_classes not in {1, 2}
        ):
            raise ModelError("pyannote 分段模型元数据不完整或不受支持")
        self.powerset_mapping = self._build_powerset_mapping()

    def _build_powerset_mapping(self) -> np.ndarray:
        """构造 powerset 类别到局部说话人 slot 的 one-hot 映射表，返回形状 `(num_classes, slots)`。

        第 0 行是全零，代表无人说话；之后按组合数从小到大枚举，顺序要和模型训练时一致喵。
        """
        rows: list[np.ndarray] = [np.zeros(self.local_speaker_slots, dtype=np.uint8)]
        for size in range(1, self.powerset_max_classes + 1):
            for combination in itertools.combinations(
                range(self.local_speaker_slots), size
            ):
                row = np.zeros(self.local_speaker_slots, dtype=np.uint8)
                row[list(combination)] = 1
                rows.append(row)
        mapping = np.stack(rows)
        if self.num_classes != len(mapping):
            raise ModelError(
                "pyannote powerset 类别数与模型元数据不一致："
                f"{len(mapping)} != {self.num_classes}"
            )
        return mapping

    def _label_windows(self, windows: np.ndarray) -> np.ndarray:
        """对一个 batch 的窗口跑分段模型，返回经 powerset 映射后的 slot 标签数组。"""
        try:
            output = self._session.run(
                [self._output_name],
                {self._input_name: windows},
            )[0]
        except Exception as exc:
            raise ModelError(f"pyannote 分段推理失败：{exc}") from exc
        if self._expected_frames is not None and np.ma.isMaskedArray(output):
            raise ModelError("分段模型返回了掩码数组")
        output = np.asarray(output)
        # 输出必须是 (batch, frames, classes) 三元组，形状不对就是模型或元数据对不上。
        if (
            output.ndim != 3
            or output.shape[0] != len(windows)
            or output.shape[2] != self.num_classes
            or (
                self._expected_frames is not None
                and (
                    output.shape[1] != self._expected_frames
                    or output.dtype.kind != "f"
                    or not np.all(np.isfinite(output))
                )
            )
        ):
            raise ModelError(f"pyannote 分段输出形状异常：{output.shape}")
        return self.powerset_mapping[np.argmax(output, axis=2)]

    def local_activity(
        self, signals: list[np.ndarray], offset: int
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        """对同一段音频的多个版本返回按帧对齐的局部说话人 slot 标签。

        返回 `(labels, centers, frame_seconds)`；输入为空、offset 越界或信号长度不一致时返回 `None`。
        """
        if not signals or offset < 0:
            return None
        n = len(signals[0])
        if (
            not n
            or offset + n > self.window_size
            or any(s.shape != (n,) for s in signals)
        ):
            return None
        # 所有版本拼进同一个 window 的同一位置，一次推理就能横向对比喵。
        windows = np.zeros((len(signals), 1, self.window_size), dtype=np.float32)
        windows[:, 0, offset : offset + n] = np.stack(signals)
        with self._lock:
            labels = self._label_windows(windows)
        # 帧中心 = 感受野一半 + 帧号 * 帧移；只保留落在 [offset, offset + n) 内的帧。
        center = (
            self.receptive_field_size // 2
            + np.arange(labels.shape[1]) * self.receptive_field_shift
        )
        keep = (center >= offset) & (center < offset + n)
        return (
            labels[:, keep, :],
            center[keep] - offset,
            self.receptive_field_shift / self.sample_rate,
        )


class _AdaptiveRuntimeMixin(_SegmentationWindows, _AdaptiveState):
    """负责加载 pyannote 分段模型、解析 powerset 元数据并做滑窗批量推理的混入类喵。"""

    # 相邻窗口的重叠比例，0.1 是 pyannote 的默认滑窗步长比例。
    window_shift_ratio = 0.1
    # 纯 overlap slot 的嵌入权重打折，只让它参与聚类、不主导说话人数。
    overlap_embedding_weight = 0.20
    # solo 证据不足 1 秒的 slot 不参与说话人数判定。
    min_solo_evidence_seconds = 1.0

    def __init__(
        self,
        segmentation_model: Path | str,
        embedding_model: Path | str,
        *,
        max_speakers: int = 8,
        min_speaker_eigengap: float = 0.01,
        min_cluster_weight_ratio: float = 0.03,
        min_solo_evidence_seconds: float = 1.0,
        min_duration_on: float = 0.3,
        min_duration_off: float = 0.5,
        boundary_padding_seconds: float = 0.25,
        num_threads: int = 2,
        provider: str = "cpu",
        batch_size: int = 1,
    ):
        """校验超参数、加载两个 ONNX 模型并读取模型元数据，任一步失败都直接抛错。"""
        self.segmentation_model = Path(segmentation_model)
        self.embedding_model = Path(embedding_model)
        if not self.segmentation_model.is_file():
            raise ModelError(f"说话人分段模型不存在：{self.segmentation_model}")
        if not self.embedding_model.is_file():
            raise ModelError(f"说话人嵌入模型不存在：{self.embedding_model}")
        if max_speakers < 1:
            raise ValueError("max_speakers must be positive")
        if not 0.0 <= min_speaker_eigengap <= 1.0:
            raise ValueError("min_speaker_eigengap must be between 0 and 1")
        if not 0.0 <= min_cluster_weight_ratio < 0.5:
            raise ValueError("min_cluster_weight_ratio must be between 0 and 0.5")
        if not 0.0 <= min_solo_evidence_seconds <= 10.0:
            raise ValueError("min_solo_evidence_seconds must be between 0 and 10")
        if min_duration_on <= 0 or min_duration_off < 0:
            raise ValueError("Diarization durations must be valid")
        if not 0.0 <= boundary_padding_seconds <= 1.0:
            raise ValueError("boundary_padding_seconds must be between 0 and 1")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        self.max_speakers = int(max_speakers)
        self.min_speaker_eigengap = float(min_speaker_eigengap)
        self.min_cluster_weight_ratio = float(min_cluster_weight_ratio)
        self.min_solo_evidence_seconds = float(min_solo_evidence_seconds)
        self.min_duration_on = float(min_duration_on)
        self.min_duration_off = float(min_duration_off)
        self.boundary_padding_seconds = float(boundary_padding_seconds)
        self.batch_size = int(batch_size)
        self.provider = provider
        self.num_threads = int(num_threads)
        super().__init__(
            self.segmentation_model, num_threads=num_threads, provider=provider
        )
        self._embedder = _build_embedding_extractor(
            self.embedding_model,
            num_threads=num_threads,
            provider=provider,
        )
        self.window_shift = max(1, int(self.window_shift_ratio * self.window_size))
        self.min_solo_evidence_samples = round(
            self.min_solo_evidence_seconds * self.sample_rate
        )
        self.embedding_dim = int(self._embedder.dim)
        if self.embedding_dim <= 0:
            raise ModelError("说话人嵌入模型返回了无效维度")

    def _chunk_count(self, sample_count: int) -> int:
        """计算覆盖整段音频需要多少个滑窗 chunk；样本数为 0 时返回 0。"""
        if sample_count <= 0:
            return 0
        if sample_count <= self.window_size:
            return 1
        base = (sample_count - self.window_size) // self.window_shift + 1
        # 尾部不足一个步长时还要补最后一个窗口，不能漏掉结尾的语音。
        has_last = ((sample_count - self.window_size) % self.window_shift) > 0
        return base + int(has_last)

    def _run_segmentation(self, audio: np.ndarray) -> np.ndarray:
        """把整段音频切成滑窗、按 `batch_size` 分批推理，返回 `(chunks, frames, slots)` 标签。"""
        total = self._chunk_count(len(audio))
        if total == 0:
            return np.zeros((0, 0, self.local_speaker_slots), dtype=np.uint8)
        # 分段模型的中间激活会随 batch 线性膨胀；默认逐个窗口跑，内存更低且耗时接近。
        batch_size = max(1, int(getattr(self, "batch_size", 1)))
        output_frames: int | None = None
        raw_labels: np.ndarray | None = None
        for batch_start in range(0, total, batch_size):
            batch_end = min(total, batch_start + batch_size)
            windows = np.zeros(
                (batch_end - batch_start, 1, self.window_size),
                dtype=np.float32,
            )
            for row, chunk_index in enumerate(range(batch_start, batch_end)):
                offset = chunk_index * self.window_shift
                chunk = audio[offset : min(len(audio), offset + self.window_size)]
                # 末尾窗口不足 `window_size`，右侧补零即可。
                windows[row, 0, : len(chunk)] = chunk
            labels = self._label_windows(windows)
            # 帧数只由第一个 batch 决定，后面按同一帧数预分配结果数组。
            if output_frames is None:
                output_frames = int(labels.shape[1])
                raw_labels = np.empty(
                    (total, output_frames, self.local_speaker_slots),
                    dtype=np.uint8,
                )
            assert raw_labels is not None
            raw_labels[batch_start:batch_end] = labels
        assert raw_labels is not None
        return raw_labels
