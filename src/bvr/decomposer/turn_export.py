"""在淡入淡出和语音活动裁剪之后，校验最终留在会议轨道里的音频喵。

通过全部检查才返回排序后的轨道和新残差，否则返回 `None` 交给上层放弃。
"""

from dataclasses import replace

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..audio import normalize_level
from .activity_identity import holds_identity
from .audio_ops import _fade_regions, _frame_activity_intervals
from .echo_evidence import guide_order
from .four_activity import explains
from .guide_coverage import accounted_speech
from .sung_evidence import consistent_role
from .turn_sources import check_pairs

# 写进候选 origins 的来源标记，表示这是经重叠对话验证的会议轮次导出。
ORIGIN = "mono:verified_overlap_turns"


def render_turns(engine, signals):
    """把每个估计信号做成候选轨，按帧活动重算 clip 并加淡入淡出，返回轨道列表喵。

    任一信号分析失败、或完全找不到活动区间时返回 `None`。
    """
    rate = engine.sample_rate
    tracks = []
    for signal in signals:
        c = engine._analyze_candidate(signal, ORIGIN)
        if c is None:
            return None
        # 检测器已经在独白和重叠词上听过这些声音；单条偏轻的估计上跑 VAD
        # 可能会漏掉一整句话，所以这里放宽门限重算活动区间。
        spans = _frame_activity_intervals(
            signal,
            rate,
            frame_ms=32,
            hop_ms=16,
            relative_floor_db=38,
            absolute_floor_dbfs=-60,
            min_duration_seconds=0.06,
            merge_gap_seconds=0.14,
        )
        # 没有任何活动区间说明这条估计压根没声音，整批放弃。
        if not spans:
            return None
        tracks.append(
            replace(
                c,
                audio=_fade_regions(signal, rate, spans, fade_ms=engine.config.fade_ms),
                clips=tuple((s, t, c.confidence) for s, t in spans),
            )
        )
    return tracks


def isolated(engine, tracks):
    """确认每条导出轨在同一时刻都只含一个说话人，且 identity 检查通过喵。

    两个 diarizer 偏移下都要过；任一不一致或 `holds_identity` 失败就返回 `False`。
    """
    rate = engine.sample_rate
    y = np.stack([c.audio for c in tracks])
    # 以约 20 ms 为半窗的滑动功率，判断某一帧这条轨是否真的有声音。
    power = uniform_filter1d(y * y, size=2 * round(0.02 * rate) + 1, axis=1)
    audible = power > 0.005 * power.max(axis=1, keepdims=True)
    for offset in (0, round(0.8 * rate)):
        result = engine._diarizer.local_activity(
            [normalize_level(c.audio) for c in tracks], offset
        )
        if result is None:
            return False
        rows, centers, hop = result
        on = audible[:, centers]
        # 有声音的帧上若被判出 >= 2 个说话人，累计超过 0.10 s 就判失败。
        if np.any(((rows.sum(2) >= 2) & on).sum(1) * hop > 0.10):
            return False
        # 沿用同一套留出身份的检查与阈值，只是仅登记该导出通道上真有能量的浊音帧。
        if not holds_identity(engine, tracks, rows * on[:, :, None], centers, hop):
            return False
    return True


def eligible(engine, mix, old):
    """判断当前配置与输入是否满足走「重叠轮次恢复」的全部前提喵。

    只要有一条不满足（例如已有身份、时长超出 2～8.5 s、所需模型缺失）就返回 `False`。
    """
    cfg, rate = engine.config, engine.sample_rate
    return not (
        engine._music_first_state is not None
        or cfg.num_speakers != -1
        or engine._gallery is not None
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_blind_speaker_separation
        or cfg.continuous_sepformer_stems
        or not cfg.enforce_extraction_consistency
        or any(c.speaker_id or c.identity_ambiguous for c in old)
        or rate != 16000
        or not 2 * rate <= len(mix) <= 8.5 * rate
        or engine._diarizer is None
        or engine._semantic is None
        or engine._blind_separator is None
        or engine._pair_separator is None
        or not engine._pair_separator.available
        or engine._wideband is None
        or not engine._wideband.available
    )


def verified_export(engine, mix, old, tracks, support):
    """依次检查解释度、语音覆盖、角色一致、单声源与两两配对，通过后返回结果喵。

    返回 `(与旧候选对齐的顺序, 新残差)`；任一项检查不过返回 `None`。
    """
    z = np.stack([c.audio for c in tracks])
    # 比对「已解释语音」时没有额外背景/残差轨道可传，所以用两个空数组占位。
    empty = np.zeros_like(mix)
    if (
        not explains(mix, z, engine.sample_rate)
        or not accounted_speech(old, tracks, empty, empty, engine.sample_rate)
        or not all(consistent_role(engine, c.audio, "speech") for c in tracks)
        or not isolated(engine, tracks)
        or not check_pairs(engine, mix, z, support)
    ):
        return None
    return guide_order(old, tracks), mix - z.sum(0)
