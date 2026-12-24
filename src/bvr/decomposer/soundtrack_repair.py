"""解决口语 turn、歌唱人声与音乐残差之间的局部冲突喵。"""

from dataclasses import replace

import numpy as np

from ..errors import BvrError
from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .cinematic_singer import recover_cinematic_singer
from .constants import _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO
from .context import _DecomposerContext
from .music_first_turns import _signal_residual_ratio
from .soundtrack_completion import complete_owned_turn
from .soundtrack_discovery import find_missed_song
from .soundtrack_faint import restore_faint_turns
from .soundtrack_gaps import recover_background_turns
from .soundtrack_partial import complete_partial_turns
from .soundtrack_provenance import transfer_models
from .soundtrack_residual import calibrated, unsupported_turn
from .soundtrack_returned_copy import restore_residual_copy
from .soundtrack_roles import correct_roles
from .soundtrack_sung_component import remove_sung_components
from .soundtrack_tail import return_sung_tails
from .soundtrack_words import recover_returning_words
from .types import _SpeechCandidate


def repair_soundtrack(
    engine: _DecomposerContext,
    mix: np.ndarray,
    tracks: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray]:
    """音乐优先路线下修正 speech/singing 归属，返回新的 tracks 与背景残差。"""
    # 只有音乐优先状态存在、且没走强制指定说话人或连续 SepFormer 路线时才处理。
    state = engine._music_first_state
    cfg = engine.config
    rate = engine.sample_rate
    if (
        state is None
        or state.route not in ("turn_grouping", "overlap_separation")
        or cfg.num_speakers != -1
        or cfg.continuous_sepformer_stems
        or getattr(engine, "_gallery", None) is not None
        or not tracks
        or engine._semantic is None
        or engine._music is None
        or engine._extractor is None
    ):
        return tracks, residual
    try:
        # 短而轻的应答不一定是误检，把孤立的非语音 turn 退回背景前要先查语义和 VAD。
        kept = [
            c
            for c in tracks
            if not (
                len(tracks) > 1
                and state.route == "turn_grouping"
                and unsupported_turn(engine, c)
            )
        ]
        if not kept:
            return tracks, residual
        # `retained` 保留过滤前的列表，后面靠它算出退回背景的音频差值。
        retained = kept.copy()
        dropped = len(tracks) - len(kept)
        # 上一轮渲染好的歌唱 stem；还没渲染过就用 vocal 区间加淡入淡出现做一份。
        old_song = (
            state.singing_rendered
            if state.singing_rendered is not None
            else _fade_regions(
                state.vocals_scaled,
                rate,
                state.vocal_music_intervals,
                fade_ms=cfg.fade_ms,
            )
        )
        song = old_song.copy()
        edits = []
        sung = []
        tails = []
        faint = []
        words = []
        copies = []
        components = []
        song_confidence = state.vocal_music_confidence
        proj: list[tuple[float, float]] = []
        holes: list[tuple[float, float]] = []
        partial: list[tuple[float, float]] = []
        # 已知有歌唱区间时先纠正角色归属，再把孤立的歌声尾巴还给 song。
        if state.vocal_music_intervals:
            kept, song, edits, sung = correct_roles(engine, state, mix, kept, song)
            keep, tails = return_sung_tails(engine, state, kept, song)
            if tails:
                kept = [kept[i] for i in keep]
                retained = [retained[i] for i in keep]
                dropped += len(tails)
                edits.extend(tails)
                sung.extend(tails)
        # overlap 路线还没标歌唱区间，先尝试找出漏掉的歌，并剔除“只有歌手”的假 turn。
        elif state.route == "overlap_separation":
            kept, song, edits, sung, song_confidence = find_missed_song(
                engine, state, mix, kept, song
            )
            keep = [
                i
                for i, t in enumerate(kept)
                if "soundtrack:only_singer" not in t.origins
            ]
            dropped += len(kept) - len(keep)
            retained = [retained[i] for i in keep]
            kept = [kept[i] for i in keep]
        # 有未解决的重叠时才做背景 turn 恢复；新找到的 sung 区间并进 revised 供后续使用。
        if state.route == "overlap_separation" and state.unresolved_overlap:
            revised = (
                replace(
                    state,
                    vocal_music_intervals=tuple(
                        merge_intervals([*state.vocal_music_intervals, *sung])
                    ),
                )
                if sung
                else state
            )
            kept, holes, diar = recover_background_turns(engine, revised, kept, mix)
            # 大段残差可能是音乐或音效，只有确认了确实缺对话才重标定已有说话人。
            if holes:
                kept, proj = calibrated(engine, revised, mix, kept)
                try:
                    kept, partial = complete_partial_turns(
                        engine, revised, mix, kept, diar, song
                    )
                except (BvrError, RuntimeError, ValueError, OSError):
                    pass  # 已经验证过的完整 turn 仍然是可信的，别因为局部失败把整轮丢掉。
            try:
                kept, faint = restore_faint_turns(
                    engine, revised, mix, kept, diar, song
                )
            except (BvrError, RuntimeError, ValueError, OSError):
                pass
    except (BvrError, RuntimeError, ValueError, OSError):
        return tracks, residual
    # 说话人与歌曲之间的搬运等量反向，先把背景的早期变化算出来，才能保持背景逐位一致。
    changed = bool(dropped or edits or proj or holes or faint)
    # 只有确实发生改动才重算背景，否则直接返回原残差对象。
    if changed:
        diff = old_song - song
        # 被剔除的 turn 音频整段回到背景。
        retained_ids = {id(c) for c in retained}
        for c in tracks:
            if id(c) not in retained_ids:
                diff += c.audio
        for old, new in zip(retained, kept, strict=True):
            if old.audio is not new.audio:
                diff += old.audio - new.audio
        background = residual + diff
    else:
        background = residual
    completed = []
    if faint and cfg.recover_dialogue_gaps:
        try:
            kept, background, completed = complete_owned_turn(
                engine,
                mix,
                kept,
                background,
                faint,
                diar[1],
                (*revised.vocal_music_intervals, *revised.unclassified_intervals),
            )
        except (BvrError, RuntimeError, ValueError, OSError):
            pass
    if state.vocal_music_intervals:
        try:
            kept, song, copies = restore_residual_copy(engine, state, mix, kept, song)
            edits.extend(copies)
        except (BvrError, RuntimeError, ValueError, OSError):
            pass
        try:
            kept, song, words = recover_returning_words(engine, state, mix, kept, song)
            edits.extend(words)
        except (BvrError, RuntimeError, ValueError, OSError):
            pass
        try:
            kept, song, components = remove_sung_components(engine, state, kept, song)
            edits.extend(components)
            sung.extend(components)
        except (BvrError, RuntimeError, ValueError, OSError):
            pass
    cinematic = []
    if cfg.cinematic_vocals and not (state.vocal_music_intervals or sung):
        try:
            kept, background, song, cinematic, song_confidence = (
                recover_cinematic_singer(engine, state, mix, kept, background, song)
            )
            edits.extend(cinematic)
            sung.extend(cinematic)
        except (BvrError, RuntimeError, ValueError, OSError):
            pass
    if not (changed or copies or words or components or cinematic):
        return tracks, residual
    # 改动后重新评估未解决重叠的残差比；`target` 是理想人声减掉歌曲后的部分。
    ratio = state.overlap_residual_ratio
    unresolved = state.unresolved_overlap
    if ratio is not None and state.speech_intervals:
        mask = _fade_regions(
            np.ones_like(mix), rate, state.speech_intervals, fade_ms=cfg.fade_ms
        )
        target = mask * (state.vocals_scaled - (song - old_song))
        total = sum((t.audio for t in kept), start=np.zeros_like(mix))
        ratio = _signal_residual_ratio(target, total * (mask > 0))
        unresolved = ratio > _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO
    # 有歌声尾巴的 track 属于配对角色修正，把对应来源标签一起记进背景模型。
    origins = {o for t in kept for o in t.origins}
    if tails:
        origins.add("soundtrack:paired_roles")
    role_models = ["audio-tagger", "spleeter", *transfer_models(origins, cfg)]
    # 一次性写回全部统计字段，中途出错也不会留下半更新的状态。
    engine._music_first_state = replace(
        state,
        background_models=(
            tuple(dict.fromkeys((*state.background_models, *role_models)))
            if cinematic or completed
            else state.background_models
        ),
        soundtrack_role_models=tuple(dict.fromkeys(role_models)) if edits else (),
        singing_rendered=song,
        vocal_music_confidence=song_confidence,
        vocal_music_intervals=tuple(
            merge_intervals([*state.vocal_music_intervals, *sung])
        ),
        soundtrack_turn_intervals=tuple(edits),
        soundtrack_projection_intervals=tuple(proj),
        soundtrack_background_turns=tuple(holes),
        soundtrack_partial_turns=tuple(partial),
        soundtrack_faint_turns=tuple(faint),
        soundtrack_completed_dialogue=tuple(completed),
        soundtrack_sung_tails=tuple(tails),
        soundtrack_singing_from_speech=tuple(
            merge_intervals([*components, *cinematic])
        ),
        soundtrack_singing_from_background=tuple(cinematic),
        soundtrack_returned_words=tuple(words),
        soundtrack_residual_copies=tuple(copies),
        overlap_residual_ratio=ratio,
        unresolved_overlap=unresolved,
        soundtrack_rejected_turns=dropped,
        accompaniment_reference_residual=residual
        if state.accompaniment_reference_residual is None
        else state.accompaniment_reference_residual,
    )
    return kept, background
