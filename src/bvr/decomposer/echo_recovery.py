"""先把直达人声分出来，再把每位通过验证的说话人连同各自的反射一起渲染回去喵。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import MasterAudio, _resample, normalize_level, remove_dc
from ..errors import BvrError
from ..timeline import merge_intervals
from .context import _DecomposerContext
from .direct_sources import source_proposals
from .echo_evidence import guide_order, preserves_echo_guides, reflection_exceptions
from .echo_filter import EchoPath, estimate_echo
from .echo_spatial import spatial_fit
from .shift_consensus import separation_views, stable_groups
from .stereo_recovery import STEREO_ORIGIN, _restore_turn_edges
from .stereo_validation import _speech_excerpts
from .sung_evidence import consistent_role, correlation
from .types import _SpeechCandidate

ORIGIN = "echo:verified_speech"


def _isolated_dry(engine, x, old, path, prepared):
    """从干声里揪出那条被回声污染、值得单独重建的语音，成功时返回单元素候选列表喵。"""
    rate = engine.sample_rate
    # 先看旧 stem 里有没有无法用延迟 tap 解释的可疑时间段。
    suspect = reflection_exceptions(old, x, path, rate)
    if suspect is None:
        return None
    c = engine._analyze_candidate(x, ORIGIN)
    if c is None:
        return None
    vectors = _speech_excerpts(engine, c)
    c = _restore_turn_edges(c, x, rate, engine.config.fade_ms)
    # 摘录之间必须足够相似，否则干声里可能混着不只一个人，不碰为妙。
    if (
        vectors is None
        or np.min(vectors @ vectors.T) < engine._engine_config.match_threshold
    ):
        return None
    if suspect:
        if engine._extractor is None or not engine.config.enable_target_extraction:
            return None
        # 旧分离器吐出的短语没法用延迟 tap 解释，于是换一个模型，
        # 只用可疑时间段以外的语音提取主说话人；它必须先复现那些争议短语，
        # 才允许让多出来的轨道退休喵。
        usable = np.zeros(len(x), dtype=bool)
        for a, b, _ in c.clips:
            usable[round(a * rate) : round(b * rate)] = True
        for lo, hi in suspect:
            # 可疑区间前后各留 1/4 秒的保护带，别让边界的残余能量混进参考。
            usable[max(0, lo - rate // 4) : hi + rate // 4] = False
        cue = x[usable][: 5 * rate]
        if len(cue) < 3 * rate:
            return None
        check = engine._extractor.extract(x, reference=normalize_level(cue))
        if correlation(check, x) < 0.94 or any(
            correlation(check[lo:hi], x[lo:hi]) < 0.94 for lo, hi in suspect
        ):
            return None
        c = replace(c, origins=(*c.origins, "voxlock:confirmed_disputed_echo"))
    # 只要有一段稳定的第二波形就一票否决，哪怕它短得做不了独立声纹；
    # 光靠回声特征没法证明这里只有一个人。
    size = 8 * rate
    starts = (
        np.linspace(0, max(0, len(x) - size), max(1, int(np.ceil(len(x) / size))))
        .round()
        .astype(int)
    )
    for start in starts:
        z = x[start : start + size]
        views = prepared if prepared is not None else separation_views(engine, z)
        # 任意 8 秒窗口里出现 2 或 3 组稳定分离结果，就说明还有别人，放弃。
        if (
            not views
            or stable_groups(views, z, 2, rate)
            or stable_groups(views, z, 3, rate)
        ):
            return None
    engine._assign_known_identities([c])
    return [c]


def _render(c: _SpeechCandidate, path: EchoPath, rate: int):
    """把回声路径作用到一条候选上，并按 tap 延迟把 clip 区间也一起平移喵。"""
    duration = len(c.audio) / rate
    # 每个原始 clip 的起止位置都要加上 0 以及各 tap 的延迟，再合并重叠部分。
    spans = merge_intervals(
        (a + lag / rate, min(duration, b + lag / rate))
        for a, b, _ in c.clips
        for lag in (0, *(k for k, _ in path.taps))
    )
    return replace(
        c,
        audio=path.apply(c.audio),
        clips=tuple((a, b, c.confidence) for a, b in spans),
        origins=tuple(dict.fromkeys((ORIGIN, *c.origins))),
    )


def recover_echo(
    engine: _DecomposerContext,
    master: MasterAudio,
    mix: np.ndarray,
    gain: float,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
):
    """带房间回声的录音走这里恢复：先估计回声路径，再分直达语音、渲染并校验喵。"""
    cfg = engine.config
    rate = engine.sample_rate
    # 只在单声道或双声道、允许 >= 2 人、未指定人数、且没被其他恢复路线标记过时尝试。
    if (
        master.channels not in (1, 2)
        or cfg.max_speakers < 2
        or cfg.num_speakers != -1
        or engine._music_first_state is not None
        or engine._semantic is None
        or engine._blind_separator is None
        or not cfg.enable_blind_speaker_separation
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enforce_extraction_consistency
        or cfg.continuous_sepformer_stems
        or any(STEREO_ORIGIN in c.origins for c in old)
    ):
        return None
    try:
        path = estimate_echo(mix, rate)
        if path is None:
            return None
        # 用估计出的路径把混音反滤波成干声，并确认干声仍然是 speech 角色。
        dry = path.invert(mix)
        if not consistent_role(engine, dry, "speech"):
            return None
        # 旧的 guide 也要同步反滤波，才能在干声域里对齐比较。
        dry_guides = [replace(g, audio=path.invert(g.audio)) for g in old]
        for parts, views in source_proposals(engine, dry, dry_guides, 2):
            # 正常分离失败时，退回到单条孤立语音的重建路线。
            if parts is None:
                parts = _isolated_dry(engine, dry, old, path, views)
            if parts and len(parts) <= cfg.max_speakers:
                try:
                    accepted = _verify_wet(
                        master, mix, gain, old, residual, parts, path, rate
                    )
                except (
                    BvrError,
                    RuntimeError,
                    ValueError,
                    OSError,
                    np.linalg.LinAlgError,
                ):
                    # 单次校验抛异常就换下一组提议，别让整个恢复流程崩掉。
                    continue
                if accepted is not None:
                    return accepted
        return None
    except (BvrError, RuntimeError, OSError, ValueError, np.linalg.LinAlgError):
        return None


def _verify_wet(master, mix, gain, old, residual, parts, path, rate):
    """把干声候选用回声路径渲染回 wet，再逐项核对残差、身份和立体声一致性喵。"""
    wet = [_render(c, path, rate) for c in parts]
    rem = mix - sum((c.audio for c in wet), start=np.zeros_like(mix))
    power = np.linalg.norm(mix)
    # 残差不能超过混音范数的 23%；轨道数没变时还要比旧残差至少好 25%。
    if np.linalg.norm(rem) > 0.23 * power or (
        len(wet) == len(old) and np.linalg.norm(rem) > 0.75 * np.linalg.norm(residual)
    ):
        return None
    # 旧轨道里已知的身份一个都不能丢。
    if {c.speaker_id for c in old if c.speaker_id} - {c.speaker_id for c in wet}:
        return None
    # 多轨时每条旧 guide 都要能被新轨道解释；单轨时不能和旧身份冲突。
    if len(wet) > 1 and not preserves_echo_guides(old, wet, parts, path, rate):
        return None
    if len(wet) == 1 and any(
        c.speaker_id and c.speaker_id != wet[0].speaker_id for c in old
    ):
        return None
    if master.channels == 2:
        # 立体声差值（side）能量若不可忽略，就必须和直达语音加回声的空间拟合吻合。
        side = gain * remove_dc(
            _resample(
                (master.samples[:, 0] - master.samples[:, 1]) * 0.5,
                master.sample_rate,
                rate,
            )
        )
        if np.linalg.norm(side) > 0.04 * power and not spatial_fit(
            side, parts, path, rate
        ):
            return None
    return guide_order(old, wet), rem
