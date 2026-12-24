"""光靠重建结果漂亮可不行，小声的一句也不许因此换了说话人喵。"""

import numpy as np

from bvr.decomposer.remix_checks import follows_gain
from bvr.decomposer.remix_partition import partition


def test_each_fragment_needs_an_owner_even_when_it_is_quiet():
    """每个碎片都得有归属，哪怕小声到几乎听不见也一样。"""
    rng = np.random.default_rng(3)
    a, b, quiet = rng.standard_normal((3, 16000)).astype("float32")
    # quiet 被压到 0.07 倍，整体能量很小。
    quiet *= 0.07
    old = np.stack([a, b, quiet])
    assert partition(old, np.stack([b, a + quiet])) == (0, 1, 0)
    # 两种划分在两条响亮声线上评分都很好，可两个独立估计里都没有 quiet，就等于没有主人。
    assert partition(old, np.stack([b, a])) is None


def test_remixes_must_follow_the_changed_voice_in_every_phrase():
    """重新混合必须在每一个短语里都跟着被改动的那路声音走。"""
    rate = 16000
    rng = np.random.default_rng(4)
    a, b = rng.standard_normal((2, rate * 8)).astype("float32")
    # raw 是 [全零, b, a]，全零那路用来占位；both 是 [a, b] 两路。
    quiet = np.zeros_like(a)
    raw = np.stack([quiet, b, a])
    both = np.stack([a, b])

    class Witness:
        """假分离见证：按传入的 mix 判断问的是哪一路，还能故意在某段词上漏响应。"""

        def __init__(self, miss_word):
            """记下是否要在 a 的响应里漏掉 15360~20480 这一段词。"""
            self.miss_word = miss_word

        def separate(self, mix):
            """对 a+a+b 返回主声道 2a（可能漏词），对 a+b+b 返回 2b。"""
            if np.allclose(mix, a + b + a):
                main = 2 * a
                if self.miss_word:
                    # 说话人整体增益接近正确，但对已知扰动的响应在这段词上没跟上。
                    main[15360:20480] = a[15360:20480]
                return np.stack([main, quiet, b])
            assert np.allclose(mix, a + b + b)
            return np.stack([a, 2 * b, quiet])

    assert follows_gain(a + b, both, raw, Witness(False), rate)
    assert not follows_gain(a + b, both, raw, Witness(True), rate)


def test_residual_spends_only_shared_uncontested_sound_inside_existing_clips():
    """残差只能花在已有 clip 内部、且双方都没争议的公共声音上。"""
    from bvr.decomposer.remix_residual import supported_residual

    rate = 16000
    t = np.arange(2 * rate) / rate
    # 用不同频率的纯音区分各路成分：a=700 Hz、b=1700 Hz，剩下三个是候选残差成分。
    tone = lambda f: np.sin(2 * np.pi * t * f).astype("float32")
    a, b = tone(700), tone(1700)
    own, disputed, other = (0.1 * tone(f) for f in (2800, 3900, 5100))
    mix = a + b + own + disputed + other
    # 两个见证都在 a 上听到 own；disputed 只有一个见证归给 b；other 谁都不认领。b 必须原样保留。
    narrow = np.stack([a + own + disputed, b])
    full = np.stack([b + disputed, a + own, other])
    ys = supported_residual(
        mix, np.stack([a, b]), narrow, full, [[(0.5, 1.5)], []], rate, 5
    )
    assert np.array_equal(b, ys[1])
    # 改动只能落在 clip 内部，两端各 0.5 秒不许碰；增益几乎全给 own，给 disputed/other 近似为零。
    change = ys[0] - a
    assert not np.any(change[: rate // 2]) and not np.any(change[3 * rate // 2 :])
    tile = slice(3 * rate // 4, 5 * rate // 4)
    gain = lambda s: change[tile] @ s[tile] / (s[tile] @ s[tile])
    assert gain(own) > 0.95 and max(abs(gain(s)) for s in (disputed, other)) < 0.03
