"""在去掉拟合伴奏床后的对话上，检验可变人数分离器的提案喵。"""

from dataclasses import replace
from itertools import combinations

import numpy as np

from ..audio import MasterAudio
from ..errors import BvrError
from ..separation.variable_count import MODEL_ID
from .context import _DecomposerContext
from .duplicate_proposal import combine_duplicate
from .recursive_four import aligned_subset
from .residual_windows import contains_two_voices
from .speech_projection import project_speech
from .subset_activity import observed_overlaps
from .subset_recovery import ORIGIN as SUBSET_ORIGIN
from .subset_recovery import _consider
from .sung_evidence import consistent_role
from .types import _SpeechCandidate
from .vocal_bus_evidence import _power, weak_bed

# 拥挤对话修复路线的路由名
ROUTE = "verified_crowded_dialogue"


def _quiet_accompaniment(mix, bed, rate):
    """判断伴奏床是否足够安静，整体能量 <=0.08²、局部 <=0.30² 才算淡定喵。"""
    if bed.shape != mix.shape or not len(mix):
        return False
    p, q = _power(mix, rate), _power(bed, rate)
    return bool(
        p.sum() > 1e-9
        and q.sum() <= 0.08**2 * p.sum()
        and np.all(q <= 0.30**2 * np.maximum(p, 0.20 * p.mean()))
    )


def _retains_accompaniment(
    bed: np.ndarray, remainder: np.ndarray, mix: np.ndarray, rate: int
) -> bool:
    """检查加性背景里是否仍完整保留了伴奏床，返回布尔值喵。"""
    # 光看对话总和合格也可能悄悄把安静的伴奏床吃掉、还落在混音容差内。
    # 所以在实际加性背景里按 0.5 秒分块找它的波形
    floor = 1e-6 * float(mix @ mix)
    blocks = max(1, round(len(mix) / (0.5 * rate)))
    for b, r in zip(
        np.array_split(bed, blocks), np.array_split(remainder, blocks), strict=True
    ):
        power = float(b @ b)
        # 每块上 remainder 与 bed 的投影应约等于 bed 自身能量，偏差过半就判失败
        if power > floor and abs(float(r @ b) - power) > 0.5 * power:
            return False
    return True


def _repairs(dry, seeds, pair):
    """先产出原始种子，再对每对种子做对齐修正后的副本喵。"""
    yield seeds
    for group in combinations(range(len(seeds)), 2):
        ids = list(group)
        corrected = aligned_subset(dry, seeds, ids, pair.separate, np.asarray, 0.80)
        if corrected is not None:
            repaired = seeds.copy()
            repaired[ids] = corrected
            yield repaired


def recover_crowded_bus(
    engine: _DecomposerContext,
    master: MasterAudio,
    mix: np.ndarray,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
    *,
    decoded: np.ndarray,
    gain: float,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """在音乐床已拟合的拥挤对话里尝试恢复更多说话人，返回轨道列表与背景或 None 喵。"""
    cfg, state, rate = engine.config, engine._music_first_state, engine.sample_rate
    # 一大堆前置条件：开关、路线、模型可用性、音频长度、单声道、人数都满足才动手
    if (
        not cfg.refine_crowded_speech
        or cfg.num_speakers != -1
        or state is None
        or state.route != "turn_grouping"
        or not state.speech_intervals
        or state.vocal_music_intervals
        or state.unclassified_intervals
        or cfg.continuous_sepformer_stems
        or not cfg.enforce_extraction_consistency
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_blind_speaker_separation
        or cfg.max_speakers < 4
        or not 1 <= len(old) < min(5, cfg.max_speakers)
        or engine._gallery is not None
        or any(c.speaker_id or c.identity_ambiguous for c in old)
        or not 2 * rate <= len(mix) <= 8 * rate
        or rate != 16000
        or not (
            master.channels == 1
            or (
                master.channels == 2
                and np.array_equal(master.samples[:, 0], master.samples[:, 1])
            )
        )
        or engine._variable_count is None
        or not engine._variable_count.available
        or engine._diarizer is None
        or engine._semantic is None
        or engine._blind_separator is None
        or engine._pair_separator is None
        or not engine._pair_separator.available
        or engine._wideband is None
        or not engine._wideband.available
        or not _quiet_accompaniment(mix, state.accompaniment_scaled, rate)
    ):
        return None
    dry = mix - state.accompaniment_scaled
    try:
        if not contains_two_voices(engine, old) or not all(
            consistent_role(engine, a, "speech") and observed_overlaps(engine, a)
            for a in (mix, dry)
        ):
            return None
        # 当最响的局部伴奏床也很弱时，避免把语音谐波从窄带模型输入里挖掉；
        # 但核验和编辑永远针对 dry 进行
        use_original = weak_bed(mix, state.accompaniment_scaled, rate)
        source = decoded if use_original else dry
        raw = engine._variable_count.separate(source)
        minimum = max(4, len(old) + 1)
        if raw is None or not minimum <= len(raw) <= 5:
            return None
        seeds = np.stack(project_speech(source, list(raw), rate))
        if use_original:
            # 公开模型要求原始 PCM 并在内部做归一化；
            # 这里把它对齐后的输出换算回 BVR 拟合伴奏床的单位
            seeds = np.stack(project_speech(dry, list(seeds * gain), rate))
        groups = [seeds]
        # 只有人数下限 <=4 时才尝试合并重复项，合并版优先尝试
        reduced = combine_duplicate(engine, dry, seeds) if minimum <= 4 else None
        if reduced is not None:
            groups.insert(0, reduced)
        for y in (
            proposal
            for group in groups
            if len(group) <= cfg.max_speakers
            for proposal in _repairs(dry, group, engine._pair_separator)
        ):
            found = _consider(engine, dry, old, y)
            if found is None:
                continue
            tracks, rem = found
            # 音乐轨是平行视图，必须检查真实的加性背景是否还在
            background = (
                residual
                + sum((c.audio for c in old), start=np.zeros_like(mix))
                - (dry - rem)
            )
            if not _retains_accompaniment(
                state.accompaniment_scaled, background, mix, rate
            ):
                continue
            # 子集恢复出的轨道补上可变人数模型的来源标记
            tracks = [
                replace(c, origins=(*c.origins, MODEL_ID))
                if SUBSET_ORIGIN in c.origins
                else c
                for c in tracks
            ]
            engine._music_first_state = replace(
                state,
                route=ROUTE,
                accompaniment_reference_residual=residual,
                unresolved_overlap=False,
                overlap_residual_ratio=float(np.linalg.norm(rem) / np.linalg.norm(dry)),
            )
            return tracks, background
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        return None
    return None
