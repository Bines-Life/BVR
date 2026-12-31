"""常规语音路由分发与 SepFormer 前端选择喵。

这里负责串起「先跑哪个前端、什么时候补跑残差、什么时候换滑窗分离」的判断，
杂鱼主人只要记住顺序别搞反就行～
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace

import numpy as np

from ..errors import BvrError
from . import single_vad
from .audio_ops import _relative_rms
from .constants import (
    _LONG_TWO_SPEAKER_DIARIZATION_MIN_SECONDS,
    _SEPARATOR_FULL_PASS_MAX_SECONDS,
    _WINDOWED_DENSE_HOP_SECONDS,
    _WINDOWED_DENSE_WINDOW_SECONDS,
    _WINDOWED_SEPARATION_WINDOW_SECONDS,
)
from .context import _DecomposerContext
from .gallery_guidance import corroborate_local_names, recover_gallery_tracks
from .gallery_native import recover_native_identities
from .gallery_overlap import recover_overlapping_tracks
from .gallery_pair import recover_short_gallery_tracks
from .gallery_peers import confirm_remaining_identity
from .music_first import _MusicFirstSeparationError
from .noise_reduction import ORIGIN as DENOISE_ORIGIN
from .noise_reduction import reduce_background
from .solo_turns import can_group_turns, separate_solo_turns
from .types import _ConventionalState, _SpeechCandidate


class SpeechRoutingMixin(_DecomposerContext):
    """语音提取的总调度入口，协调 SepFormer 前端、盲剥离与 diarization 的选择喵。"""

    def _extract_speech_tracks(
        self, mixture_scaled: np.ndarray
    ) -> tuple[list[_SpeechCandidate], np.ndarray, list[str]]:
        """提取全部语音候选，返回候选列表、残差和告警喵。

        先试 music-first 路径，不行再走常规路径；开了 gallery 引导时还会做身份补救。
        """
        # 一个 Decomposer 实例在一次评测里可能连续处理多个文件，
        # 上一轮残留的 music-first 上下文必须在这里清掉，绝不能串到下一次调用。
        self._music_first_state = None
        self._pending_speech_bus = None
        music_warning = None
        try:
            music_first = self._extract_music_first_speech_tracks(mixture_scaled)
        except _MusicFirstSeparationError as exc:
            music_warning = f"music_first_separation_failed:{exc}"
        else:
            if music_first is not None:
                return music_first
        self._speech_progress_span = (0.08, 0.68)
        self._progress_update("speech", 0.08, "正在核对背景和独立话轮")
        # 连续盲分离和声纹库引导需与原始参考使用同一输入。
        cfg = self.config
        short = len(mixture_scaled) <= 8 * self.sample_rate
        cleaned = (
            reduce_background(self, mixture_scaled)
            if cfg.enable_background_reduction
            and not cfg.continuous_sepformer_stems
            and not cfg.gallery_guided
            and (short or can_group_turns(self))
            else None
        )
        turns = (
            separate_solo_turns(self, mixture_scaled)
            if cleaned is None
            else separate_solo_turns(self, cleaned, original=mixture_scaled)
        )
        if turns is not None:
            previous, residual = turns
            warnings: list[str] = []
        else:
            self._progress_update("speech", 0.08, "正在执行常规语音分轨")
            # 重叠语音的弱声与空间信息可能被增强模型破坏，先分离原始信号。
            if short:
                self._pending_speech_bus = cleaned
            cleaned = None
            previous, residual, warnings = self._extract_conventional_speech_tracks(
                mixture_scaled
            )
        if cleaned is not None:
            residual = mixture_scaled.copy()
            for candidate in previous:
                candidate.origins = (*candidate.origins, DENOISE_ORIGIN)
                residual -= candidate.audio
        self._progress_update("speech", 0.69, "常规语音分轨完成")
        if (
            self.config.gallery_guided
            and self._gallery is not None
            and self._blind_separator is not None
        ):
            try:
                profiles = self._gallery_snapshot
                if profiles is None:
                    profiles = self._gallery.search_snapshot(include_enrollments=True)
                for recover in (
                    recover_gallery_tracks,
                    recover_overlapping_tracks,
                    recover_short_gallery_tracks,
                ):
                    guided = recover(self, mixture_scaled, previous, profiles)
                    if guided is None:
                        continue
                    previous, residual = guided
                    # 常规路径的轨诊断已经作废，只保留带 `_failed` 后缀的失败告警。
                    warnings = [
                        w for w in warnings if w.partition(":")[0].endswith("_failed")
                    ]
                    ambiguous = sum(c.identity_ambiguous for c in previous)
                    if ambiguous:
                        warnings.append(f"ambiguous_speaker_identities:{ambiguous}")
                native = recover_native_identities(
                    self, mixture_scaled, previous, profiles
                )
                if native is not None:
                    residual = mixture_scaled.copy()
                    for track in native:
                        residual -= track.audio
                    previous = native
                names_changed = native is not None or bool(
                    corroborate_local_names(self, profiles, previous)
                )
                confirmed = confirm_remaining_identity(
                    self, profiles, mixture_scaled, previous
                )
                if confirmed is not None:
                    previous = confirmed
                if names_changed or confirmed is not None:
                    warnings = [
                        w
                        for w in warnings
                        if not w.startswith("ambiguous_speaker_identities:")
                    ]
                    ambiguous = sum(c.identity_ambiguous for c in previous)
                    if ambiguous:
                        warnings.append(f"ambiguous_speaker_identities:{ambiguous}")
            except (
                BvrError,
                RuntimeError,
                ValueError,
                OSError,
                sqlite3.Error,
                np.linalg.LinAlgError,
            ) as exc:
                # gallery 侧的数据库、数值或模型异常统一降级成告警，不阻断主流程。
                warnings.append(f"gallery_guidance_unavailable:{exc}")
        if music_warning:
            warnings.append(music_warning)
        return previous, residual, warnings

    def _extract_conventional_speech_tracks(
        self, mixture_scaled: np.ndarray
    ) -> tuple[list[_SpeechCandidate], np.ndarray, list[str]]:
        """常规路径的四步流水线：建状态、跑前端、盲剥离、收集并收尾喵。"""
        self._conventional_progress(0.0, "正在准备常规语音分轨")
        state = self._initialize_conventional_state(mixture_scaled)
        if single_vad.requested(self.config):
            self._conventional_progress(0.20, "正在检测单人语音区间")
            candidate = self._analyze_candidate(mixture_scaled, single_vad.ORIGIN)
            if candidate is not None:
                candidate = single_vad.prepare(
                    candidate, mixture_scaled, self.sample_rate, self.config
                )
            if candidate is not None:
                state.candidates.append(candidate)
                state.residual -= candidate.audio
            return self._finalize_conventional_candidates(state)
        self._conventional_progress(0.20, "正在用盲分离提取说话人")
        self._run_sepformer_frontends(state)
        self._conventional_progress(0.62, "正在剥离残差中的说话人")
        self._run_blind_peeling(state)
        self._conventional_progress(0.82, "正在按说话人提取语音")
        self._extract_diarization_candidates(state)
        self._conventional_progress(0.92, "正在收尾并校验候选")
        return self._finalize_conventional_candidates(state)

    def _initialize_conventional_state(
        self, mixture_scaled: np.ndarray
    ) -> _ConventionalState:
        """跑一遍 diarization，把目标人数、聚类原型等装进 `_ConventionalState` 喵。

        返回的 state 会被后续各阶段就地改写；`mixture_scaled` 是归一化后的混合波形。
        """
        cfg = self.config
        self._conventional_progress(None, "正在识别说话人")
        diarization = (
            self._diarizer.process(mixture_scaled, self.sample_rate)
            if self._diarizer is not None
            else None
        )
        self._conventional_progress(0.08, "正在计算说话人特征")
        diarization = self._extraction_diarization(diarization)
        estimated_target = (
            int(diarization.num_speakers) if diarization is not None else 0
        )
        # `num_speakers > 0` 时听用户的；否则优先用 diarization 估计值，估不出来就退到上限。
        target_count = min(
            cfg.max_speakers,
            cfg.num_speakers
            if cfg.num_speakers > 0
            else (estimated_target if estimated_target > 0 else cfg.max_speakers),
        )
        # 只有「长音频 + 未知人数 + 恰好估计出两人」这一种退化场景才放宽口径，
        # 其余情况保持保守，别自作聪明加聚类。
        long_unknown_two_speaker = (
            diarization is not None
            and self._extractor is not None
            and cfg.num_speakers == -1
            and not cfg.continuous_sepformer_stems
            and estimated_target == 2
            and target_count == 2
            and len(mixture_scaled)
            >= round(_LONG_TWO_SPEAKER_DIARIZATION_MIN_SECONDS * self.sample_rate)
        )
        reference_diarization = diarization
        # 上述长两人场景用 raw_segments 做参考：未合并的标签更细，聚类原型才够分。
        if long_unknown_two_speaker and diarization is not None:
            raw_speakers = {segment.speaker for segment in diarization.raw_segments}
            if len(raw_speakers) >= target_count:
                reference_diarization = replace(
                    diarization,
                    segments=diarization.raw_segments,
                )
        prototypes = (
            self._diarization_prototypes(mixture_scaled, reference_diarization)
            if reference_diarization is not None
            else {}
        )
        self._conventional_progress(0.16, "说话人特征已就绪")
        # 原型数量和目标人数对得上时优先直接按 diarization 抽，少踩盲分离的坑。
        prefer_diarization_extraction = (
            long_unknown_two_speaker and len(prototypes) >= target_count
        )
        return _ConventionalState(
            mixture_scaled=mixture_scaled,
            residual=mixture_scaled.copy(),
            candidates=[],
            warnings=[],
            diarization=diarization,
            estimated_target=estimated_target,
            target_count=target_count,
            reference_diarization=reference_diarization,
            prototypes=prototypes,
            diarization_cluster_ids=set(prototypes),
            next_cluster_id=max(prototypes, default=-1) + 1,
            covered_clusters=set(),
            mismatch_rejections=0,
            crosstalk_fallbacks=0,
            frontend_candidates=[],
            allow_voxlock_residual=not prefer_diarization_extraction,
            prefer_diarization_extraction=prefer_diarization_extraction,
        )

    def _run_sepformer_frontends(self, state: _ConventionalState) -> None:
        """先跑盲分离前端，必要时补跑残差恢复，最后判断要不要切滑窗分离喵。"""
        cfg = self.config
        blind_separator = getattr(self, "_blind_separator", None)
        use_windowed_frontend = blind_separator is not None and len(
            state.mixture_scaled
        ) > round(_SEPARATOR_FULL_PASS_MAX_SECONDS * self.sample_rate)
        if blind_separator is not None and not state.prefer_diarization_extraction:
            self._conventional_progress(
                None,
                "正在用滑窗 SepFormer 分离说话人"
                if use_windowed_frontend
                else "正在用 SepFormer 分离说话人",
            )
            try:
                (
                    state.residual,
                    state.candidates,
                    state.next_cluster_id,
                    state.covered_clusters,
                    frontend_fallbacks,
                    frontend_echo_collapse,
                ) = self._separate_initial_speakers(
                    state.mixture_scaled,
                    state.prototypes,
                    state.diarization_cluster_ids,
                    state.estimated_target,
                    state.next_cluster_id,
                )
                state.crosstalk_fallbacks += frontend_fallbacks
                state.frontend_candidates = list(state.candidates)
                if use_windowed_frontend:
                    # 长音频已经用滑窗得到全局候选，不再让残差通道或二次切窗重跑模型。
                    state.using_windowed_separation = bool(state.candidates)
                    state.allow_voxlock_residual = not state.candidates
                    self._conventional_progress(0.60, "滑窗分离完成")
                else:
                    original_count = sum(
                        "sepformer:voiceprint_recovery" not in candidate.origins
                        for candidate in state.candidates
                    )
                    # 固定三源前端如果只用到一两路，或者迟滞的 echo mask 塌成了同一个人，
                    # 就不算给出了「还有别的说话人」的证据，后面的 voxlock 残差通道要关掉。
                    state.allow_voxlock_residual = not frontend_echo_collapse and (
                        len(state.candidates) >= blind_separator.num_sources
                        or state.target_count > original_count
                    )
                    self._conventional_progress(0.42, "正在整理盲分离结果")
            except (BvrError, RuntimeError, ValueError, OSError) as exc:
                if cfg.separator_device != "cpu":
                    raise BvrError(
                        f"SepFormer {cfg.separator_device} 推理失败；可改用 CPU 重试：{exc}"
                    ) from exc
                state.warnings.append(f"blind_speaker_separation_failed:{exc}")

        if not use_windowed_frontend:
            # 候选不足三路，或估计人数超过 3 时，才值得再补跑一轮 SepFormer 残差恢复。
            if (
                blind_separator is not None
                and state.allow_voxlock_residual
                and state.candidates
                and not cfg.continuous_sepformer_stems
                and (
                    len(state.candidates) < blind_separator.num_sources
                    or max(state.estimated_target, cfg.num_speakers) > 3
                )
            ):
                self._conventional_progress(None, "正在恢复漏检说话人")
                self._run_sepformer_recovery(state)
                self._conventional_progress(0.54, "漏检说话人恢复完成")

            self._conventional_progress(None, "正在检查滑窗分离")
            self._maybe_switch_to_windowed_separation(state, blind_separator)
        self._conventional_progress(0.60, "分离前端完成")

    def _run_sepformer_recovery(self, state: _ConventionalState) -> None:
        """在残差上再跑一次 SepFormer，捞回固定前端漏掉的说话人喵。

        只有候选数确实增加且达到 4 个时，才可能关掉后续的 blind peeling。
        """
        if len(state.residual) > round(
            _SEPARATOR_FULL_PASS_MAX_SECONDS * self.sample_rate
        ):
            state.warnings.append("sepformer_residual_pass_skipped:long_audio")
            return
        try:
            candidates_before_recovery = len(state.candidates)
            (
                state.residual,
                state.candidates,
                state.next_cluster_id,
                recovered_clusters,
                recovered_fallbacks,
            ) = self._recover_speakers_with_sepformer(
                state.residual,
                state.candidates,
                state.prototypes,
                state.diarization_cluster_ids,
                state.next_cluster_id,
            )
            state.covered_clusters.update(recovered_clusters)
            state.crosstalk_fallbacks += recovered_fallbacks
            state.frontend_candidates = list(state.candidates)
            if (
                len(state.candidates) > candidates_before_recovery
                and len(state.candidates) >= 4
            ):
                residual_rms = float(
                    np.sqrt(np.mean(np.square(state.residual, dtype=np.float64)))
                )
                mixture_rms = float(
                    np.sqrt(np.mean(np.square(state.mixture_scaled, dtype=np.float64)))
                )
                # 残差恢复凑到四个说话人、未解释比例又只剩一小截时，
                # 后续 blind peeling 基本只会放大分离伪影；
                # 残差还很大则说明固定前端可能真漏了人，不能急着关。
                if residual_rms <= 0.15 * mixture_rms:
                    state.allow_voxlock_residual = False
        except (BvrError, RuntimeError, ValueError, OSError) as exc:
            state.warnings.append(f"sepformer_residual_pass_failed:{exc}")

    def _maybe_switch_to_windowed_separation(
        self, state: _ConventionalState, blind_separator: object | None
    ) -> None:
        """残差占比偏高且音频长于一个窗口时，改用滑窗分离并整体替换候选喵。"""
        cfg = self.config
        window_length = round(_WINDOWED_SEPARATION_WINDOW_SECONDS * self.sample_rate)
        # 条件很长，一句话：未知人数、非连续 stem、还允许 voxlock 残差、
        # 音频比一个窗口长，且不属于「候选两人以内、diarization 也只估出两人」的简单局。
        if not (
            blind_separator is not None
            and cfg.num_speakers == -1
            and not cfg.continuous_sepformer_stems
            and state.allow_voxlock_residual
            and len(state.mixture_scaled) > window_length
            and not (len(state.candidates) <= 2 and state.estimated_target <= 2)
        ):
            return
        pre_voxlock_residual_ratio = _relative_rms(state.residual, state.mixture_scaled)
        # 残差本来就在 12% 以下，说明前端已解释得不错，切窗纯属白费算力。
        if pre_voxlock_residual_ratio <= 0.12:
            return
        self._windowed_progress_cursor = 0.42
        try:
            windowed_candidates, windowed_silhouette = (
                self._separate_speakers_in_windows(state.mixture_scaled)
            )
            windowed_candidates, windowed_silhouette = self._retry_windowed_variants(
                state.mixture_scaled,
                windowed_candidates,
                windowed_silhouette,
            )
            if windowed_candidates and self._should_use_windowed_separation(
                full_count=len(state.candidates),
                windowed_count=len(windowed_candidates),
                diarization_count=state.estimated_target,
                residual_ratio=pre_voxlock_residual_ratio,
                windowed_silhouette=windowed_silhouette,
            ):
                for windowed_candidate in windowed_candidates:
                    windowed_candidate.cluster_id = state.next_cluster_id
                    state.next_cluster_id += 1
                state.candidates = windowed_candidates
                state.residual = state.mixture_scaled.copy()
                for windowed_candidate in state.candidates:
                    state.residual -= windowed_candidate.audio
                state.allow_voxlock_residual = False
                state.using_windowed_separation = True
                state.frontend_candidates = list(state.candidates)
                # 之前的候选已被整批替换，全文件前端统计的 fallback 次数
                # 不再描述即将进入收尾的轨道，直接清零。
                state.crosstalk_fallbacks = 0
        except (BvrError, RuntimeError, ValueError, OSError) as exc:
            state.warnings.append(f"windowed_speaker_separation_failed:{exc}")

    def _retry_windowed_variants(
        self,
        mixture_scaled: np.ndarray,
        windowed_candidates: list[_SpeechCandidate],
        windowed_silhouette: float,
    ) -> tuple[list[_SpeechCandidate], float]:
        """滑窗结果不够可信时，依次试更短窗口和更小 hop，最后再上密集滑窗喵。"""
        if not self._should_retry_short_windows(
            len(windowed_candidates),
            windowed_silhouette,
            self.config.max_speakers,
        ):
            return windowed_candidates, windowed_silhouette
        best_candidates = windowed_candidates
        best_silhouette = windowed_silhouette
        best_rank = self._windowed_result_rank(
            (best_candidates, best_silhouette),
            self.config.max_speakers,
        )
        candidate_counts = [len(best_candidates)]

        def consider(candidates: list[_SpeechCandidate], silhouette: float) -> None:
            """只有排名更高才替换，立即释放较差变体的整轨音频喵。"""
            nonlocal best_candidates, best_silhouette, best_rank
            rank = self._windowed_result_rank(
                (candidates, silhouette),
                self.config.max_speakers,
            )
            if rank <= best_rank:
                candidates.clear()
                return
            if best_candidates is not candidates:
                best_candidates.clear()
            best_candidates = candidates
            best_silhouette = silhouette
            best_rank = rank

        # 把重试阶段剩余的进度区间均分给四个变体，进度条才能反映真实耗时。
        progress_start = getattr(self, "_windowed_progress_cursor", 0.42)
        retry_end = min(0.60, max(progress_start, 0.57))
        step = max(0.0, (retry_end - progress_start) / 4.0)
        # 窗口从 6s 一路缩到 2.5s，hop 取窗口一半，相邻窗口保持 50% 重叠。
        for index, (candidate_window, candidate_hop) in enumerate(
            (
                (6.0, 3.0),
                (4.0, 2.0),
                (3.0, 1.5),
                (2.5, 1.25),
            )
        ):
            short_candidates, short_silhouette = self._separate_speakers_in_windows(
                mixture_scaled,
                window_seconds=candidate_window,
                hop_seconds=candidate_hop,
                progress_span=(
                    progress_start + step * index,
                    progress_start + step * (index + 1),
                ),
            )
            if short_candidates:
                candidate_counts.append(len(short_candidates))
                consider(short_candidates, short_silhouette)
        if self._should_try_dense_overlap_window(candidate_counts):
            dense_candidates, dense_silhouette = self._separate_speakers_in_windows(
                mixture_scaled,
                window_seconds=_WINDOWED_DENSE_WINDOW_SECONDS,
                hop_seconds=_WINDOWED_DENSE_HOP_SECONDS,
                progress_span=(retry_end, 0.60),
            )
            if dense_candidates:
                consider(dense_candidates, dense_silhouette)
        return best_candidates, best_silhouette
