"""从一条验证过的 stereo speech bus 里，重新提取盖在独立歌曲上的对白喵。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import MasterAudio, _resample, remove_dc
from ..errors import BvrError
from ..timeline import merge_intervals
from .audio_ops import _fade_regions, _frame_activity_intervals
from .constants import _MUSIC_FIRST_MAX_RECONSTRUCTION_ERROR
from .context import _DecomposerContext
from .guide_coverage import accounted_speech
from .music_first_activity import _fit_music_stems
from .music_first_turns import _signal_residual_ratio
from .program_guides import preserves_guides, uncertain_song_intervals
from .program_positions import program_positions
from .program_windows import guided_dialogue, independent_dialogue
from .solo_position import solo_positions
from .sung_evidence import consistent_role, correlation, scores, sung_confidence
from .types import _SpeechCandidate


def separate_program_dialogue(
    engine: _DecomposerContext,
    master: MasterAudio,
    mix: np.ndarray,
    gain: float,
    guides: list[_SpeechCandidate],
):
    """尝试把 dialogue 和 song 从 stereo 混合里分开并各自验证，成功返回 candidate 与残差喵。

    只处理双声道、单说话人配置、盲分离启用、且之前没有已验证 overlap 的素材。
    先估出两个声源的位置把 dialogue 和 song 拆开，两种角色指认都试一遍，
    任何一道校验不过就换下一个假设，都不行返回 None。
    """
    state = engine._music_first_state
    cfg = engine.config
    rate = engine.sample_rate
    # 入口门禁：不是双声道、缺少必要模型、配置不对、或者已经有 verified overlap 就不做喵。
    if (
        state is None
        or master.channels != 2
        or engine._music is None
        or engine._semantic is None
        or engine._blind_separator is None
        or cfg.num_speakers != -1
        or cfg.continuous_sepformer_stems
        or not cfg.enforce_extraction_consistency
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_blind_speaker_separation
        or state.verified_overlap_intervals
    ):
        return None
    # side 取 (L - R) / 2 并重采样到工作采样率，去掉 DC 后乘上增益喵。
    side = (
        remove_dc(
            _resample(
                (master.samples[:, 0] - master.samples[:, 1]) * 0.5,
                master.sample_rate,
                rate,
            )
        )
        * gain
    )
    # 先试 program 位置估计，不行再退回 solo 位置估计，两个都给不出就放弃。
    pos = program_positions(mix, side, rate) or solo_positions(mix, side, rate)
    if pos is None:
        return None
    a, b = pos
    # mid/side 下两个源的位置是 a 和 b，按 (side - b * mix) / (a - b) 解出其中一个喵。
    one = (side - b * mix) / (a - b)
    two = mix - one
    try:
        # 两个假设各试一次：先当 one 是对白，再当 two 是对白。
        for dialogue, song in ((one, two), (two, one)):
            # 两个声源的角色都要通过语义一致性检验：对白得像 speech，歌得像 music。
            if not consistent_role(engine, dialogue, "speech") or not consistent_role(
                engine, song, "music"
            ):
                continue
            fitted = _fit_music_stems(song, *engine._music.separate(song, rate))
            if fitted is None or fitted[2] > _MUSIC_FIRST_MAX_RECONSTRUCTION_ERROR:
                continue
            vocals, music, _ = fitted
            # 单独再验证一次 vocal stem：整首歌经常只被打上泛泛的 music 标签，
            # 哪怕歌词明明听得见喵。
            song_parts = np.array_split(vocals, max(1, round(len(mix) / (5 * rate))))
            evidence = [sung_confidence(engine, p) for p in song_parts]
            # 每一片都像演唱才算 recognized；对白和 vocal 太相关也不行，那是没分干净。
            recognized = all(evidence)
            if abs(correlation(vocals, dialogue)) > 0.18:
                continue
            # 伴奏那一路至少要真的有音乐味。
            if scores(engine, music)["music"] < 0.45:
                continue
            # 有 guide 时先用 guide 引导提取，不行再让对白通道独立提取喵。
            candidates = guided_dialogue(engine, dialogue, guides)
            if candidates is None:
                candidates = independent_dialogue(engine, dialogue)
            if candidates is None:
                continue
            if not accounted_speech(
                (g for g in guides if g.speaker_id is not None),
                candidates,
                vocals,
                music,
                rate,
            ):
                continue
            # 任何一条有把握的已知 speech guide 都不许从提案里消失。要逐条旧 clip
            # 局部检查，因为波形投影可能把混着的 guide 解释掉喵。
            if not preserves_guides(engine, guides, candidates, vocals, music):
                continue
            speech = sum((c.audio for c in candidates), start=np.zeros_like(mix))
            ratio = _signal_residual_ratio(dialogue, speech)
            # 提取出的 speech 相对对白通道的残差超过 30% 就认为还有东西没提出来。
            if ratio > 0.30:
                continue
            # 用帧活动检测划出 vocal 的活动区间：相对底噪 38 dB，绝对下限 -57 dBFS。
            intervals = tuple(
                _frame_activity_intervals(
                    vocals, rate, relative_floor_db=38, absolute_floor_dbfs=-57
                )
            )
            if not intervals:
                continue
            unclassified: tuple[tuple[float, float], ...] = ()
            # 没被语义确认为演唱时，只保留旧 singing 区间，而且只改有证据的部分喵。
            if not recognized:
                selection = uncertain_song_intervals(
                    state, guides, candidates, dialogue, vocals, music, intervals, rate
                )
                if selection is None:
                    continue
                intervals, unclassified = selection
            sung = _fade_regions(vocals, rate, intervals, fade_ms=cfg.fade_ms)
            # 把这一轮的结论写回 state：route 根据有没有确认是演唱来区分，
            # 未确认时保留原来的 vocal_music_confidence 更保守喵。
            engine._music_first_state = replace(
                state,
                route="stereo_dialogue_over_song"
                if recognized
                else "stereo_dialogue_over_music",
                vocals_scaled=vocals,
                accompaniment_scaled=music,
                vocal_music_intervals=intervals,
                vocal_music_confidence=state.vocal_music_confidence
                if intervals and not recognized
                else min(evidence),
                music_intervals=((0, len(mix) / rate),),
                speech_intervals=tuple(
                    merge_intervals((s, e) for c in candidates for s, e, _ in c.clips)
                ),
                speech_turns=sum(len(c.clips) for c in candidates),
                unclassified_intervals=unclassified,
                unresolved_overlap=False,
                overlap_residual_ratio=ratio,
                conservative_embedding_fallbacks=0,
                background_models=("audio-tagger", "spleeter", "sepformer-libri3mix"),
            )
            # 残差就是从 mix 里拿走新提的 speech 和确认的 sung 之后剩下的部分。
            return candidates, mix - speech - sung, []
    except (BvrError, RuntimeError, OSError, ValueError, np.linalg.LinAlgError):
        return None
    return None
