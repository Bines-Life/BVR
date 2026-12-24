"""在接受立体声反解结果之前，先确认里面确实是两个独立语音源喵。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import MasterAudio, _resample, remove_dc
from ..errors import BvrError
from ..timeline import merge_intervals
from .audio_ops import _fade_regions, _frame_activity_intervals
from .context import _DecomposerContext
from .stereo_cues import stereo_pan_pair
from .stereo_validation import (
    _distinct_voices,
    _guide_order,
    _shared_residual,
    _simultaneous,
    _speech_excerpts,
)
from .types import _SpeechCandidate

# 写进候选 origins 的来源标记，后续阶段靠它识别这是立体声反解出来的轨道。
STEREO_ORIGIN = "stereo:verified_positions"


def _restore_turn_edges(
    c: _SpeechCandidate, audio: np.ndarray, rate: int, fade_ms: float
) -> _SpeechCandidate:
    """把紧挨 VAD 命中片段的可闻起音和尾音捞回来，供后续语音校验使用喵。"""
    # 帧长 40 ms、hop 20 ms，门限给得比较松，只抓和已有 clip 相连的部分。
    activity = _frame_activity_intervals(
        audio,
        rate,
        frame_ms=40,
        hop_ms=20,
        relative_floor_db=35,
        absolute_floor_dbfs=-58,
        min_duration_seconds=0.06,
        merge_gap_seconds=0.12,
    )
    # 孤立的响声不能凭空造出新的 clip，跨大段空隙也不去桥接，只做本 clip 附近的延伸。
    spans = [(lo, hi) for lo, hi, _ in c.clips]
    j = 0
    for lo, hi, _ in c.clips:
        while j < len(activity) and activity[j][1] <= lo:
            j += 1
        k = j
        while k < len(activity) and activity[k][0] < hi:
            start, end = activity[k]
            # 活动段和现有 clip 至少重叠 40 ms 才算同一段语音的延伸，最多往外扩 0.45 s。
            if min(hi, end) - max(lo, start) >= 0.04:
                spans.append((max(start, lo - 0.45), min(end, hi + 0.45)))
            k += 1
    spans = merge_intervals(spans)
    return replace(
        c,
        audio=_fade_regions(audio, rate, spans, fade_ms=fade_ms),
        clips=tuple((lo, hi, c.confidence) for lo, hi in spans),
    )


def recover_stereo_speakers(
    engine: _DecomposerContext,
    master: MasterAudio,
    mixture_scaled: np.ndarray,
    gain: float,
    guides: list[_SpeechCandidate],
) -> list[_SpeechCandidate] | None:
    """从双声道立体声里反解出两个说话人，并通过全部物理与身份校验才返回喵。

    条件不满足或任一验证失败返回 `None`，调用方会退回原来的单声道结果。
    """
    cfg = engine.config
    # 只有「双声道 + 1~2 个引导候选 + 未知或两人 + 相应开关打开 + 非 music-first」才值得试。
    if (
        master.channels != 2
        or len(guides) not in (1, 2)
        or cfg.num_speakers not in (-1, 2)
        or cfg.max_speakers < 2
        or not cfg.enable_blind_speaker_separation
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enforce_extraction_consistency
        or cfg.continuous_sepformer_stems
        or engine._semantic is None
        or engine._music_first_state is not None
    ):
        return None
    pans = stereo_pan_pair(master)
    if pans is None:
        return None
    # 用 0.5 * (L - R) 当作 side 信号，并重采样到引擎的工作采样率。
    side = (
        remove_dc(
            _resample(
                0.5 * (master.samples[:, 0] - master.samples[:, 1]),
                master.sample_rate,
                engine.sample_rate,
            )
        )
        * gain
    )
    if len(side) != len(mixture_scaled):
        return None
    # 两源线性模型：side = pan_a * a + pan_b * b，mixture = a + b，解出 a 和 b。
    first = (side - pans[1] * mixture_scaled) / (pans[0] - pans[1])
    images = (first, mixture_scaled - first)
    recovered = []

    def two_voices(pair: list[_SpeechCandidate]) -> bool:
        """对一对候选分别抽语音片段做 embedding，判断是不是两个不同的人喵。"""
        va, vb = (_speech_excerpts(engine, c) for c in pair)
        return (
            va is not None
            and vb is not None
            and _distinct_voices(
                va,
                vb,
                engine._engine_config.match_threshold,
                cfg.extraction_consistency_margin,
            )
        )

    try:
        for audio in images:
            c = engine._analyze_candidate(audio, STEREO_ORIGIN)
            if c is None:
                return None
            recovered.append(c)
        if not _simultaneous(
            recovered[0].audio, recovered[1].audio, engine.sample_rate
        ) or not two_voices(recovered):
            return None
        # 太轻的起音可能把短校验片段搅乱：扩展后的片段若过不了校验，
        # 就保留已经验证过的 VAD 片段，不强行延长。
        extended = [
            _restore_turn_edges(c, audio, engine.sample_rate, cfg.fade_ms)
            for c, audio in zip(recovered, images, strict=True)
        ]
        if any(
            a.clips != b.clips for a, b in zip(recovered, extended, strict=True)
        ) and two_voices(extended):
            recovered = extended
    except (BvrError, OSError, ValueError, RuntimeError):
        return None
    engine._assign_known_identities(recovered)
    a, b = recovered
    if a.speaker_id is not None and a.speaker_id == b.speaker_id:
        return None
    order = _guide_order(guides, recovered, engine.sample_rate)
    if order is None:
        return None
    result = [recovered[i] for i in order]
    if len(guides) == 2 and _shared_residual(guides, result, engine.sample_rate):
        return None
    # 区分两类来源：用于佐证的上游模型，和真正供应导出波形的立体声反解。
    guide_origins = tuple(
        dict.fromkeys(f"guide:{o}" for g in guides for o in g.origins)
    )
    for c in result:
        c.origins = (*c.origins, *guide_origins)
    return result
