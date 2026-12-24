"""波形改动不仅要有声轨支持，还得原始混音本身也认可才行喵。"""

from __future__ import annotations

import numpy as np

from bvr.decomposer.soundtrack_pair import competing_song
from bvr.decomposer.soundtrack_repeat import _shared_bins
from bvr.decomposer.soundtrack_residual import restore_projection


def test_residual_copy_is_removed_without_adding_a_second_voice():
    """人声估计里残留的乐夏拷贝要去掉，而且不能顺手补进第二个人声，杂鱼主人可别搞反了。"""
    rate = 16000
    rng = np.random.default_rng(9)
    a = rng.normal(0, 0.07, 2 * rate).astype("float32")
    b = rng.normal(0, 0.008, len(a)).astype("float32")
    guide = a * 0.8
    delta = restore_projection(a + b, a + b, guide, rate)
    # 校正量要真的把 a 往 guide 拉近，同时和背景 b 基本不相关，免得误伤背景。
    assert delta is not None and np.linalg.norm(
        a - guide - delta
    ) < 0.4 * np.linalg.norm(a - guide)
    assert abs(delta @ b) / (np.linalg.norm(delta) * np.linalg.norm(b)) < 0.03
    # 当原始混音本身就支持 guide 现有增益时，人声估计里那份衰减拷贝不算背景里也有一份的证据。
    assert restore_projection(a, guide, guide, rate) is None


def test_transferring_singer_preserves_a_short_word_on_the_same_guide():
    """同一条 guide 上既有短词又有歌声时，搬走歌声不能把短词一起带走。"""
    r = 16000
    t = np.arange(r) / r
    word = (np.sin(2 * np.pi * 380 * t) * ((t > 0.4) & (t < 0.55))).astype("float32")
    singer = (np.sin(2 * np.pi * 890 * t) * 0.35).astype("float32")
    guide = word + singer
    moved = competing_song(guide, word, singer)
    kept = guide - moved
    # 留下的应该基本等于 word，搬走的应该基本等于 singer。
    assert np.linalg.norm(kept - word) < 0.05 * np.linalg.norm(word)
    assert np.linalg.norm(moved - singer) < 0.05 * np.linalg.norm(singer)


def test_second_pass_moves_repeated_speech_only_inside_existing_support():
    """二遍处理只允许在既有语音支撑范围内搬动重复语音，别越界乱动喵。"""
    r = 16000
    t = np.arange(2 * r) / r
    phrase = (
        0.15 * np.sin(2 * np.pi * (440 * t + 31 * t * t)) * (t > 0.4) * (t < 1.4)
    ).astype("float32")
    sung = (0.09 * np.sin(2 * np.pi * 1170 * t)).astype("float32")
    prior = 0.75 * phrase
    remaining = 0.25 * phrase + sung
    # 盲分离通道里还漏了点歌声，独立残差里两者都有，所以只在 prior 非零处允许搬动。
    shift = _shared_bins(0.25 * phrase + 0.35 * sung, remaining, prior)
    assert not np.any(shift[prior == 0])
    assert np.linalg.norm(remaining - shift - sung) < 0.15 * np.linalg.norm(
        0.25 * phrase
    )


def test_residual_dialogue_copy_leaves_a_simultaneous_competing_voice_in_song():
    """残差里的对白拷贝要被拿回来，同时并发的竞争歌声得老老实实留在 song 里。"""
    from scipy.signal import lfilter

    from bvr.decomposer.soundtrack_copy import supported_copy

    rate = 16000
    t = np.arange(2 * rate) / rate
    rng = np.random.default_rng(31)

    def voice(pitch):
        """造一条带气声和颤音的合成嗓音，基频由 pitch 决定喵。"""
        breath = lfilter([0.15], [1, -0.85], rng.standard_normal(len(t)))
        phase = 2 * np.pi * (pitch * t + 8 * t**2)
        return (
            (np.sin(phase) + 0.35 * np.sin(phase * 2) + 0.25 * breath)
            * (0.6 + 0.3 * np.sin(7 * t))
        ).astype("float32")

    speaker, singer = voice(211), voice(615)
    bed = 0.18 * rng.normal(size=len(t)).astype("float32")
    prior = 0.6 * speaker
    suggestion = 0.4 * speaker + 0.16 * singer
    song = 0.4 * speaker + singer
    moved = supported_copy(suggestion, song, song + bed, prior, singer)
    # 最小二乘分解：搬回来的结果里说话人分量为正、歌手分量几乎为零。
    gain = np.linalg.lstsq(np.stack((speaker, singer, bed), 1), moved, rcond=None)[0]
    assert gain[0] > 0.15 and abs(gain[1]) < 0.02
    # 当原始混音和残差里都没有那个说出的词时，即使 guide 匹配或估计里含歌手，也不该搬拷贝。
    no_copy = supported_copy(suggestion, singer, singer + bed, prior, singer)
    assert np.linalg.norm(no_copy) < 0.025 * np.linalg.norm(singer)
    assert not np.any(supported_copy(singer, song, song + bed, prior, singer))
