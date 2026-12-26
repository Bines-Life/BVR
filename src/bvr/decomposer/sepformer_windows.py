"""分窗运行 SepFormer 分离并做多尺度结果筛选喵。长音频会被切成重叠窗口逐段分离，再靠 embedding 聚类拼回全局轨道。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.signal.windows import tukey

from ..audio import (
    remove_dc,
)
from ..embedding import (
    l2_normalize,
)
from ..speaker_clustering import (
    _cosine_distance,
    _normalize_embeddings,
    _weighted_silhouette,
    cluster_constrained_speaker_embeddings,
)
from ..timeline import (
    merge_intervals,
)
from .audio_ops import (
    _active_rms_dbfs,
    _fade_regions,
    _frame_activity_intervals,
)
from .constants import (
    _WINDOWED_ACTIVITY_ABSOLUTE_MARGIN_DB,
    _WINDOWED_ACTIVITY_FRAME_MS,
    _WINDOWED_ACTIVITY_GAP_SECONDS,
    _WINDOWED_ACTIVITY_HOP_MS,
    _WINDOWED_ACTIVITY_MIN_SECONDS,
    _WINDOWED_ACTIVITY_RELATIVE_FLOOR_DB,
    _WINDOWED_DENSE_MAX_CANDIDATES,
    _WINDOWED_MIN_REPLACEMENT_SILHOUETTE,
    _WINDOWED_MIN_STEM_CORRELATION,
    _WINDOWED_MIN_STEM_RMS_RATIO,
    _WINDOWED_MIN_TAIL_ADVANCE_SECONDS,
    _WINDOWED_RECALL_WEIGHT,
    _WINDOWED_SEPARATION_HOP_SECONDS,
    _WINDOWED_SEPARATION_WINDOW_SECONDS,
    _WINDOWED_WEIGHT_POWER,
)
from .context import _DecomposerContext
from .types import (
    _SpeechCandidate,
    _WindowedSpeakerStem,
)

_STITCH_CHUNK_SAMPLES = 262_144


def _interval_mask(
    sample_count: int,
    sample_rate: int,
    intervals: Sequence[tuple[float, float]],
) -> np.ndarray:
    """把时间区间列表转成布尔采样掩码，返回长度等于 `sample_count` 的数组。越界部分会被夹到合法范围内喵。"""
    mask = np.zeros(sample_count, dtype=bool)
    for start, end in intervals:
        first = max(0, min(sample_count, round(start * sample_rate)))
        last = max(first, min(sample_count, round(end * sample_rate)))
        if last > first:
            mask[first:last] = True
    return mask


class SepFormerWindowMixin(_DecomposerContext):
    """分窗跑 SepFormer、再把各窗口的局部 stem 拼成全局说话人轨道的 mixin 喵。"""

    def _separate_speakers_in_windows(
        self,
        mixture: np.ndarray,
        *,
        window_seconds: float = _WINDOWED_SEPARATION_WINDOW_SECONDS,
        hop_seconds: float = _WINDOWED_SEPARATION_HOP_SECONDS,
        progress_span: tuple[float, float] | None = None,
    ) -> tuple[list[_SpeechCandidate], float]:
        """把长录音按窗口逐个分离，再把局部轨道拼成全局轨道。

        返回 `(候选列表, 剪枝后的 silhouette)`；没有盲分离器、窗口参数非法，或音频短到
        不足两个窗口时直接返回空结果喵。`progress_span` 可覆盖本轮的进度区间，默认沿用
        既有的小步进策略，供后续重试变体共享剩余区间喵。
        """
        if self._blind_separator is None or window_seconds <= 0.0 or hop_seconds <= 0.0:
            return [], 0.0
        sample_rate = self.sample_rate
        window_samples = round(window_seconds * sample_rate)
        hop_samples = round(hop_seconds * sample_rate)
        total_samples = len(mixture)
        if total_samples <= window_samples:
            return [], 0.0

        # 逐个 hop 推进窗口；最后一个窗口若越界就回退对齐到音频末尾。
        starts: list[int] = []
        for raw_start in range(0, total_samples, hop_samples):
            start = (
                raw_start
                if raw_start + window_samples <= total_samples
                else max(0, total_samples - window_samples)
            )
            minimum_tail_advance = round(
                _WINDOWED_MIN_TAIL_ADVANCE_SECONDS * sample_rate
            )
            if (
                window_seconds == _WINDOWED_SEPARATION_WINDOW_SECONDS
                and start == total_samples - window_samples
                and len(starts) >= 4
                and start - starts[-1] < minimum_tail_advance
            ):
                # 回退对齐的尾窗口如果离上一个窗口太近，内容基本是重复的。
                # 保留对齐后的尾窗口，但替换掉冗余的前一个窗口，免得几乎相同的
                # 局部 stem 被聚成额外的全局说话人；要求前面已有四个窗口，
                # 这样短录音仍能保留每一个桥接视角喵。
                starts[-1] = start
            elif start not in starts:
                starts.append(start)
        if len(starts) < 2:
            return [], 0.0

        # origin 标签会写进候选的来源记录里，方便回溯是哪条路径产出的。
        origin = "sepformer:windowed_3mix"
        rows: list[_WindowedSpeakerStem] = []
        # 多轮重试各自占一小段进度，避免每轮都从同一位置重新开始喵。
        if progress_span is None:
            cursor = getattr(self, "_windowed_progress_cursor", 0.42)
            span_end = min(0.60, cursor + 0.03)
        else:
            cursor, span_end = progress_span
        self._windowed_progress_cursor = span_end
        self._conventional_progress(None, f"正在滑窗分离 {len(starts)} 个窗口")
        for chunk_id, start in enumerate(starts):
            end = min(total_samples, start + window_samples)
            segment = mixture[start:end]
            raw_stems = self._blind_separator.separate(segment)
            self._conventional_progress(
                cursor + (span_end - cursor) * (chunk_id + 1) / len(starts),
                f"滑窗分离 {chunk_id + 1}/{len(starts)}",
            )
            mixture64 = remove_dc(segment).astype(np.float64)
            mixture_norm = float(np.linalg.norm(mixture64))
            # 整段近似静音时跳过，后面做归一化会除以零呢。
            if mixture_norm <= 1e-12:
                continue
            # 每个 stem 先做长度对齐、去直流，再找出活跃采样点并算它与混合信号的相关性。
            prepared: list[
                tuple[
                    np.ndarray,
                    float,
                    float,
                    tuple[tuple[float, float], ...],
                    np.ndarray,
                ]
            ] = []
            for stem in raw_stems:
                array = np.asarray(stem, dtype=np.float32).reshape(-1)
                if len(array) < len(segment):
                    array = np.pad(array, (0, len(segment) - len(array)))
                array = np.ascontiguousarray(array[: len(segment)])
                centered = remove_dc(array).astype(np.float64)
                active_intervals = _frame_activity_intervals(
                    centered,
                    sample_rate,
                    frame_ms=_WINDOWED_ACTIVITY_FRAME_MS,
                    hop_ms=_WINDOWED_ACTIVITY_HOP_MS,
                    relative_floor_db=_WINDOWED_ACTIVITY_RELATIVE_FLOOR_DB,
                    absolute_floor_dbfs=None,
                    min_duration_seconds=_WINDOWED_ACTIVITY_MIN_SECONDS,
                    merge_gap_seconds=_WINDOWED_ACTIVITY_GAP_SECONDS,
                )
                if not active_intervals:
                    continue
                active_mask = _interval_mask(
                    len(segment), sample_rate, active_intervals
                )
                if not np.any(active_mask):
                    continue
                active_stem = centered[active_mask]
                active_mixture = mixture64[active_mask]
                stem_norm = float(np.linalg.norm(active_stem))
                active_mixture_norm = float(np.linalg.norm(active_mixture))
                if stem_norm <= 1e-12 or active_mixture_norm <= 1e-12:
                    continue
                signed_correlation = float(
                    np.dot(active_stem, active_mixture)
                    / (stem_norm * active_mixture_norm)
                )
                active_rms = float(
                    np.sqrt(np.mean(np.square(active_stem, dtype=np.float64)))
                )
                prepared.append(
                    (
                        array,
                        signed_correlation,
                        active_rms,
                        active_intervals,
                        active_mask,
                    )
                )
            accepted: list[
                tuple[
                    np.ndarray,
                    float,
                    float,
                    tuple[tuple[float, float], ...],
                    _SpeechCandidate,
                ]
            ] = []
            for (
                array,
                signed_correlation,
                active_rms,
                active_intervals,
                active_mask,
            ) in prepared:
                # 相关性取绝对值判断强弱，但符号要留到后面用来对齐极性。
                correlation = abs(signed_correlation)
                if correlation < _WINDOWED_MIN_STEM_CORRELATION:
                    continue
                window_score = correlation * active_rms
                # SepFormer 的输出通道可能带着相反的波形符号。
                # 所以在算 embedding 和拼接之前，先把每个局部 stem 对齐到混合信号；
                # 不然同一说话人在互不重叠窗口里的片段，最后算最小二乘增益时会互相抵消喵。
                if signed_correlation < 0.0:
                    array = -array
                active_audio = np.zeros_like(array, dtype=np.float32)
                active_audio[active_mask] = array[active_mask]
                candidate = self._analyze_separated_stem(
                    np.ascontiguousarray(array[active_mask], dtype=np.float32),
                    origin,
                )
                if candidate is None:
                    continue
                accepted.append(
                    (
                        active_audio,
                        active_rms,
                        window_score,
                        active_intervals,
                        candidate,
                    )
                )
            # 窗口里的相对阈值以本窗口最强 stem 为基准，太弱的当作分离残渣丢掉。
            max_active_rms = max(
                (item[1] for item in accepted),
                default=0.0,
            )
            max_window_score = max(
                (item[2] for item in accepted),
                default=0.0,
            )
            if max_active_rms <= 1e-12 or max_window_score <= 1e-12:
                continue
            for (
                active_audio,
                active_rms,
                window_score,
                active_intervals,
                candidate,
            ) in accepted:
                if active_rms < _WINDOWED_MIN_STEM_RMS_RATIO * max_active_rms:
                    continue
                rows.append(
                    _WindowedSpeakerStem(
                        start_sample=start,
                        end_sample=end,
                        chunk_id=chunk_id,
                        audio=active_audio,
                        embedding=candidate.embedding,
                        score=window_score,
                        relative_score=window_score / max_window_score,
                        confidence=candidate.confidence,
                        active_intervals=active_intervals,
                        active_seconds=sum(
                            end_seconds - start_seconds
                            for start_seconds, end_seconds in active_intervals
                        ),
                    )
                )

        if len(rows) < 2:
            return [], 0.0
        # 用 chunk_id 作为 must-link 分组约束，同一窗口里的 stem 不拆开；权重取窗口长度。
        clustered = cluster_constrained_speaker_embeddings(
            np.stack([row.embedding for row in rows]),
            groups=[row.chunk_id for row in rows],
            weights=np.asarray(
                [row.end_sample - row.start_sample for row in rows],
                dtype=np.float64,
            ),
            max_speakers=self.config.max_speakers,
        )
        point_silhouettes = clustered.point_silhouettes
        # 轮廓长度对不上时用 -2.0 兜底，表示这一行没有可信的 silhouette 证据喵。
        if len(point_silhouettes) != len(rows):
            point_silhouettes = tuple(-2.0 for _ in rows)
        cluster_rows: dict[int, list[int]] = {
            label: [] for label in range(clustered.num_speakers)
        }
        for index, label in enumerate(clustered.labels):
            cluster_rows[int(label)].append(index)

        # 先把各簇的活跃区间映射到全局时间并合并，总时长短于阈值的簇直接丢掉。
        kept_labels: list[int] = []
        short_clusters_dropped = 0
        for label, indices in cluster_rows.items():
            group_rows = [rows[index] for index in indices]
            cluster_active_intervals = merge_intervals(
                (
                    row.start_sample / sample_rate + start_seconds,
                    row.start_sample / sample_rate + end_seconds,
                )
                for row in group_rows
                for start_seconds, end_seconds in row.active_intervals
            )
            active_seconds = sum(end - start for start, end in cluster_active_intervals)
            if active_seconds < self.config.min_speaker_track_seconds:
                short_clusters_dropped += 1
                continue
            kept_labels.append(label)
        if not kept_labels:
            return [], float(clustered.silhouette)

        mixture_mean = float(np.mean(mixture, dtype=np.float64))
        candidates: list[_SpeechCandidate] = []
        low_energy_clusters_dropped = 0
        # 各簇复用同一对拼接缓冲区，避免上一簇的整段 float64 数组还占着内存喵。
        stitched = np.zeros(total_samples, dtype=np.float64)
        weight_sum = np.zeros(total_samples, dtype=np.float64)
        for label in kept_labels:
            indices = cluster_rows[label]
            group = sorted(
                (rows[index] for index in indices),
                key=lambda row: row.start_sample,
            )
            # 按窗口起点排序后做加权拼接：Tukey 窗在边缘渐隐，权重还带分数幂，
            # 让证据强的窗口占更大比重。
            max_score = max(max(row.score, 1e-4) for row in group)
            stitched.fill(0.0)
            weight_sum.fill(0.0)
            for row in group:
                audio = row.audio.astype(np.float64)
                span = slice(row.start_sample, row.end_sample)
                existing_weight = weight_sum[span]
                mask = existing_weight > 0.0
                # 与已有轨道重叠超过半秒时检查极性，反相就先翻回来再叠加喵。
                if int(np.count_nonzero(mask)) > round(0.5 * sample_rate):
                    existing = stitched[span][mask] / existing_weight[mask]
                    left = remove_dc(audio[mask])
                    right = remove_dc(existing)
                    if float(np.dot(left, right)) < 0.0:
                        audio = -audio
                relative = max(row.score, 1e-4) / max_score
                taper = tukey(len(audio), 0.15)
                weight = taper * (relative**_WINDOWED_WEIGHT_POWER)
                stitched[span] += audio * weight
                weight_sum[span] += weight
            valid_weight = weight_sum > 1e-9
            np.divide(stitched, weight_sum, out=stitched, where=valid_weight)
            del valid_weight
            track = stitched
            energy = float(np.dot(track, track))
            if energy <= 1e-12:
                continue
            # 用最小二乘系数把拼接轨道缩放到混合信号的幅度，系数近似为零说明这条轨没东西。
            centered_dot = 0.0
            for start in range(0, total_samples, _STITCH_CHUNK_SAMPLES):
                end = min(total_samples, start + _STITCH_CHUNK_SAMPLES)
                mixture_chunk = (
                    np.asarray(mixture[start:end], dtype=np.float64) - mixture_mean
                )
                centered_dot += float(np.dot(track[start:end], mixture_chunk))
            coefficient = centered_dot / energy
            if abs(coefficient) <= 1e-8:
                continue
            scaled = (track * coefficient).astype(np.float32)
            # 缩放之后再测活跃区间，绝对下限比配置阈值再放宽一点，避免边界被切掉。
            intervals = _frame_activity_intervals(
                scaled,
                sample_rate,
                frame_ms=_WINDOWED_ACTIVITY_FRAME_MS,
                hop_ms=_WINDOWED_ACTIVITY_HOP_MS,
                relative_floor_db=_WINDOWED_ACTIVITY_RELATIVE_FLOOR_DB,
                absolute_floor_dbfs=(
                    self.config.min_track_rms_dbfs
                    - _WINDOWED_ACTIVITY_ABSOLUTE_MARGIN_DB
                ),
                min_duration_seconds=_WINDOWED_ACTIVITY_MIN_SECONDS,
                merge_gap_seconds=_WINDOWED_ACTIVITY_GAP_SECONDS,
            )
            active_duration = sum(end - start for start, end in intervals)
            if active_duration < self.config.min_speaker_track_seconds:
                low_energy_clusters_dropped += 1
                continue
            active_level = _active_rms_dbfs(scaled, sample_rate, intervals)
            if active_level is None or active_level < self.config.min_track_rms_dbfs:
                low_energy_clusters_dropped += 1
                continue
            masked = _fade_regions(
                scaled,
                sample_rate,
                intervals,
                fade_ms=self.config.fade_ms,
            )
            # 置信度、窗口证据和 silhouette 都按各行的活跃时长加权平均喵。
            total_row_active = sum(row.active_seconds for row in group)
            weighted_evidence = sum(
                row.relative_score * row.active_seconds for row in group
            ) / max(1e-9, total_row_active)
            clustered_silhouette = sum(
                float(point_silhouettes[index]) * rows[index].active_seconds
                for index in indices
            ) / max(1e-9, total_row_active)
            confidence = float(
                np.clip(
                    sum(row.confidence * row.active_seconds for row in group)
                    / max(1e-9, total_row_active),
                    0.0,
                    1.0,
                )
            )
            candidates.append(
                _SpeechCandidate(
                    audio=masked,
                    clips=tuple((start, end, confidence) for start, end in intervals),
                    embedding=l2_normalize(clustered.centroids[label]),
                    confidence=confidence,
                    origins=(origin,),
                    cluster_id=label,
                    window_evidence=float(weighted_evidence),
                    window_support=len({row.chunk_id for row in group}),
                    cluster_silhouette=float(clustered_silhouette),
                )
            )
        kept, pruning_counts = self._prune_windowed_candidates(
            candidates,
            mixture=mixture,
        )
        # 剪枝后只保留幸存的簇，再在剩余样本上重算 silhouette 作为这条路径的评分。
        retained_source_labels = {
            int(candidate.cluster_id)
            for candidate in kept
            if candidate.cluster_id is not None
        }
        retained_rows = [
            index
            for index, label in enumerate(clustered.labels)
            if int(label) in retained_source_labels
        ]
        post_prune_silhouette = 0.0
        if len(retained_source_labels) >= 2 and len(retained_rows) >= 2:
            remapped = {
                label: position
                for position, label in enumerate(sorted(retained_source_labels))
            }
            normalized_rows, row_weights = _normalize_embeddings(
                np.stack([rows[index].embedding for index in retained_rows]),
                np.asarray(
                    [max(rows[index].active_seconds, 1e-3) for index in retained_rows],
                    dtype=np.float64,
                ),
            )
            silhouette, _ = _weighted_silhouette(
                _cosine_distance(normalized_rows),
                np.asarray(
                    [remapped[int(clustered.labels[index])] for index in retained_rows],
                    dtype=np.int64,
                ),
                row_weights,
            )
            post_prune_silhouette = float(silhouette)
        # 把各类丢弃/合并计数汇总成诊断标签，挂在幸存候选上方便排查喵。
        diagnostics: list[str] = []
        for name, count in (
            ("windowed_short_clusters_dropped", short_clusters_dropped),
            ("windowed_low_energy_clusters_dropped", low_energy_clusters_dropped),
            (
                "windowed_duplicate_clusters_dropped",
                pruning_counts["duplicate_dropped"],
            ),
            (
                "windowed_duplicate_clusters_merged",
                pruning_counts["duplicate_merged"],
            ),
            (
                "windowed_redundant_clusters_dropped",
                pruning_counts["redundant_dropped"],
            ),
        ):
            if count:
                diagnostics.append(f"{name}:{count}")
        for cluster_id, candidate in enumerate(kept):
            candidate.cluster_id = cluster_id
            candidate.window_diagnostics = tuple(diagnostics)
        return kept, post_prune_silhouette

    @staticmethod
    def _should_use_windowed_separation(
        *,
        full_count: int,
        windowed_count: int,
        diarization_count: int,
        residual_ratio: float,
        windowed_silhouette: float,
    ) -> bool:
        """判断分窗分离的结果是否比全量分离更值得采用。

        说话人很少或残差比例已经很低时不折腾；分窗数更多时要用 silhouette 超过替换下限来兜底喵。
        """
        if full_count <= 2 and diarization_count <= 2:
            return False
        # 残差占比不超过 0.12 说明全量分离已经解释得差不多了，没必要换。
        if residual_ratio <= 0.12:
            return False
        if windowed_count > full_count:
            return windowed_silhouette >= _WINDOWED_MIN_REPLACEMENT_SILHOUETTE
        return windowed_silhouette >= 0.65

    @staticmethod
    def _select_windowed_result(
        results: Sequence[tuple[list[_SpeechCandidate], float]],
        *,
        max_speakers: int,
    ) -> tuple[list[_SpeechCandidate], float]:
        """从多组 `(候选列表, silhouette)` 里挑出得分最高的一组返回，输入为空时返回空结果喵。"""
        if not results:
            return [], 0.0
        return max(
            results,
            key=lambda item: SepFormerWindowMixin._windowed_result_rank(
                item, max_speakers
            ),
        )

    @staticmethod
    def _windowed_result_rank(
        item: tuple[list[_SpeechCandidate], float],
        max_speakers: int,
    ) -> tuple[float, float, int]:
        """返回多尺度滑窗结果的排序键，供全量选择与增量重试共用喵。"""
        denominator = max(1, max_speakers)
        count = len(item[0])
        silhouette = item[1]
        recall_evidence = min(
            1.0,
            max(
                0.0,
                silhouette / _WINDOWED_MIN_REPLACEMENT_SILHOUETTE,
            ),
        )
        return (
            silhouette
            + _WINDOWED_RECALL_WEIGHT * count / denominator * recall_evidence,
            silhouette,
            count,
        )

    @staticmethod
    def _should_retry_short_windows(
        candidate_count: int,
        silhouette: float,
        max_speakers: int,
    ) -> bool:
        """silhouette 偏低且候选数还没接近上限时返回真，表示值得换更短的窗口再试一轮喵。"""
        return silhouette < 0.5 and candidate_count < min(max_speakers, 7)

    @staticmethod
    def _should_try_dense_overlap_window(
        candidate_counts: Sequence[int],
    ) -> bool:
        """每一轮候选数都很少时返回真，提示再用密集重叠窗口碰一次运气喵；传入空序列则为假。"""
        return bool(candidate_counts) and max(candidate_counts) <= (
            _WINDOWED_DENSE_MAX_CANDIDATES
        )
