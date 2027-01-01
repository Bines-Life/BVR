"""只在经过独立验证的 speech-over-music 区间里替换 turn 的音频片段喵。"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from itertools import pairwise
from math import ceil

import numpy as np

from ..audio import MasterAudio, _resample, remove_dc
from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .constants import _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO
from .context import _DecomposerContext
from .continuous_music import continuous_pair
from .music_first_turns import _signal_residual_ratio
from .music_overlap_evidence import verified_music_pair
from .music_overlap_render import MusicEdits
from .music_overlap_tracks import assign_pair
from .stereo_validation import _simultaneous
from .types import _MusicFirstState, _SpeechCandidate


def _blocks(
    tracks: list[_SpeechCandidate], state: _MusicFirstState, n: int, rate: int
) -> Iterator[tuple[int, int, int, int]]:
    """滑过三组不相交区间，产出可重做的 speech+music 块及其模型 context 喵。

    每个块产出 `(lo, hi, start, end)`：lo..hi 是要替换的 speech 被 music 覆盖区间，
    start..end 是带上下文的范围。已确认的 singing 和未分类音频永远不进上下文。
    """
    # 三个位分别表示：1 speech、2 music、4 已确认 singing 或未分类；
    # 用 XOR 维护掩码，只有当掩码恰好是 3 时才是我们要的 speech+music 且没混别的东西喵。
    endpoints: dict[float, int] = {}
    speech = (
        # speech 区间两侧各放宽 0.20 秒，给边界处的 fade 留余量。
        (max(0, s - 0.20), min(n / rate, e + 0.20))
        for t in tracks
        for s, e, _ in t.clips
    )
    for bit, spans in (
        (1, speech),
        (2, state.music_intervals),
        (4, (*state.vocal_music_intervals, *state.unclassified_intervals)),
    ):
        for s, e in merge_intervals(spans):
            for t in (s, e):
                endpoints[t] = endpoints.get(t, 0) ^ bit
    mask = 0
    since = 0.0
    for e in sorted(endpoints):
        s, since = since, e
        previous = mask
        mask ^= endpoints[e]
        # 只处理掩码从别的状态切换成 3 的那一段，别把上一段重复产出喵。
        if previous != 3:
            continue
        start, end = round(s * rate), round(e * rate)
        # 不足 2 秒的块做分离也验证不出什么，跳过。
        if end - start < round(2 * rate):
            continue
        # 每隔 8 秒切一刀，避免单次分离的窗口太长；切点四舍五入到采样点。
        cuts = (
            np.linspace(start, end, ceil((end - start) / (8 * rate)) + 1)
            .round()
            .astype(int)
        )
        for lo, hi in pairwise(cuts):
            # 每个子块左右各带 1 秒上下文，但不许越过整个 speech+music 区间的边界。
            yield int(lo), int(hi), max(start, int(lo) - rate), min(end, int(hi) + rate)


def recover_music_overlap(
    engine: _DecomposerContext,
    master: MasterAudio,
    mix: np.ndarray,
    gain: float,
    tracks: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray]:
    """对满足条件的 music-first 结果逐块做盲分离验证并替换，返回新 tracks 和 residual 喵。

    route 不是 `turn_grouping` 或 `overlap_separation`、配置没开齐、或者缺少盲分离器时
    原样返回，不会偷偷改任何东西。
    """
    state = engine._music_first_state
    cfg = engine.config
    rate = engine.sample_rate
    # 门禁一口气列完：单说话人、超过 1 个 speaker、关掉相关开关、走连续 core 时都不做喵。
    if (
        state is None
        or state.route not in ("turn_grouping", "overlap_separation")
        or not tracks
        or cfg.num_speakers == 1
        or cfg.max_speakers < 2
        or not cfg.enable_blind_speaker_separation
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enforce_extraction_consistency
        or cfg.continuous_sepformer_stems
        or engine._blind_separator is None
        or engine._semantic is None
    ):
        return tracks, residual
    # overlap_separation 这条路本来就是重试，门槛更严：必须真的 unresolved、残差够大、
    # 而且是双声道，三者缺一就收手，别浪费一次盲分离喵。
    retry = state.route == "overlap_separation"
    if retry and (
        not state.unresolved_overlap
        or (state.overlap_residual_ratio or 0.0) < 0.45
        or master.channels != 2
    ):
        return tracks, residual
    blocks = list(_blocks(tracks, state, len(mix), rate))
    if not blocks:
        return tracks, residual
    side = None
    # 双声道时用 (L - R) / 2 重采样到工作采样率当 side 信号，长度对不上就不用。
    if master.channels == 2:
        diff = _resample(
            0.5 * (master.samples[:, 0] - master.samples[:, 1]),
            master.sample_rate,
            rate,
        )
        if len(diff) == len(mix):
            side = remove_dc(diff) * gain
    edits = MusicEdits(tracks, residual, state.accompaniment_scaled, rate)
    accepted: list[tuple[float, float]] = []
    spatial: list[tuple[float, float]] = []
    for lo, hi, start, end in blocks:
        # 在当前块的上下文里独立分离一次，看能不能得到一对可信的语音与伴奏。
        pair = verified_music_pair(
            engine,
            mix[start:end],
            None if side is None else side[start:end],
            state.vocals_scaled[start:end],
            state.accompaniment_scaled[start:end],
        )
        # core 是去掉两侧上下文后真正要替换的那段，相对 start 的偏移。
        core = slice(lo - start, hi - start)
        # 三个都过才替换：有 pair、重试时必须带空间信息、核心段确实同时出现两个声音喵。
        if (
            pair is None
            or (retry and not pair.spatial)
            or not _simultaneous(
                pair.speakers[0].audio[core], pair.speakers[1].audio[core], rate
            )
        ):
            continue
        order = assign_pair(
            engine, edits.tracks, pair.speakers, edits.anchors, lo, hi, lo - start
        )
        if order is None:
            continue
        edits.apply(pair, order, lo, hi, start)
        accepted.append((lo / rate, hi / rate))
        # 只有走空间解的那部分才计入 spatial_overlap_intervals。
        if pair.spatial:
            spatial.append((lo / rate, hi / rate))
    models = [*state.background_models, "sepformer-libri3mix"]
    if not accepted and master.channels == 1:
        whole = continuous_pair(engine, state, mix, tracks)
        if whole is not None:
            edits.tracks = whole.speakers
            edits.bed = whole.accompaniment
            edits.residual = mix.copy()
            for t in edits.tracks:
                edits.residual -= t.audio
            models.append("convtasnet-libri3mix-16k")
            # 与局部恢复一样，此字段记录新波形替换的范围。
            accepted.append((0.0, len(mix) / rate))
    if accepted:
        # 拿整段录音和最初那版独立 vocal 估计比残差，别只比新两条 stem 自己的和，
        # 那样等于拿自己的答案批自己的卷子，漏掉的语音根本看不出来喵。
        expected = _fade_regions(
            state.vocals_scaled, rate, state.speech_intervals, fade_ms=cfg.fade_ms
        )
        extracted = np.zeros_like(mix)
        for candidate in edits.tracks:
            extracted += candidate.audio
        ratio = _signal_residual_ratio(expected, extracted)
        # 只要残差超标，或者本来就没解决且连残差都没测过，就算 unresolved 喵。
        engine._music_first_state = replace(
            state,
            route="verified_overlap",
            accompaniment_scaled=edits.bed,
            overlap_residual_ratio=ratio,
            unresolved_overlap=(
                ratio > _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO
                or (state.unresolved_overlap and state.overlap_residual_ratio is None)
            ),
            verified_overlap_intervals=tuple(merge_intervals(accepted)),
            spatial_overlap_intervals=tuple(merge_intervals(spatial)),
            background_models=tuple(dict.fromkeys(models)),
        )
    return edits.tracks, edits.residual
