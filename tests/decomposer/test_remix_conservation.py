"""别因为另外两位说话人完好无损，就放过漏掉的那一句话喵。"""

import numpy as np

from bvr.decomposer.remix_checks import survives_exclusions
from bvr.decomposer.remix_conservation import anchored_fit, retains_fragments
from bvr.decomposer.remix_partition import partition


def test_anchor_exception_needs_the_same_preexisting_hole_and_both_witnesses():
    """锚点豁免必须同时满足：空洞本来就存在，而且两个见证都认这个洞。"""
    rng = np.random.default_rng(22)
    rate = 16000
    wave = rng.normal(0, 0.08, (3, rate * 8)).astype("float32")
    mix = wave.sum(0)
    tile = slice(2 * 5120, 3 * 5120)
    target = wave.copy()
    # target[0] 在这一个 tile 上本来就是静音，其余部分和 wave 一致。
    target[0, tile] = 0
    # old 与 new 都带着同一个预存空洞，narrow/wide 两个测量也一致，才允许保留。
    assert anchored_fit(mix, target, target, wave, wave, [0], rate)
    # old 没有这个洞、任一个测量不认洞、或者保留组指向别的路，都不给豁免。
    assert not anchored_fit(mix, wave, target, wave, wave, [0], rate)
    assert not anchored_fit(mix, target, target, wave, target, [0], rate)
    assert not anchored_fit(mix, target, target, wave, wave, [2], rate)


def test_a_whole_quiet_fragment_cannot_be_deleted_in_an_otherwise_good_join():
    """整体拼接再漂亮，也不能把一整段安静的片段偷偷删掉。"""
    rng = np.random.default_rng(21)
    rate = 16000
    a = rng.standard_normal(rate * 4).astype("float32")
    b = np.zeros_like(a)
    tile = slice(25000, 30000)
    # a 在这个 tile 上是静音，b 只在同一个 tile 上有 0.2 倍的 a 内容，两段永不重叠。
    b[tile] = 0.2 * a[tile]
    a[tile] = 0
    assert retains_fragments([a, b], a + b, rate)
    # 把 b 的这段内容删掉后，光看 a 也听不出毛病，可 b 的整个碎片就没了。
    assert not retains_fragments([a, b], a, rate)


def test_a_spare_channel_must_not_reveal_a_short_fourth_voice():
    """多出来的备用通道不能偷偷暴露出一个很短的第四人声。"""
    rng = np.random.default_rng(7)
    rate = 16000
    s = rng.standard_normal((3, rate * 8)).astype("float32")
    extra = np.zeros_like(s[0])
    # extra 只在 5120~10240 这一小段出现，占整段录音的比例很低。
    extra[5120:10240] = 0.6 * rng.standard_normal(5120)
    # 四个 pieces：s[0] 被拆成 0.4 和 0.6 两半，外加 s[1] 和 s[2]。
    pieces = np.stack([s[0] * 0.4, s[1], s[2], s[0] * 0.6])
    assert partition(pieces, s[[2, 0, 1]], 3) == (0, 1, 2, 0)

    class Witness:
        """假见证：每轮换一个被排除的槽位，并带上指定的残余通道。"""

        def __init__(self, residual):
            """记下要冒充残余的波形，并把轮次计数清零。"""
            self.spare = residual
            self.i = 0

        def separate(self, x):
            """每被调用一次就换一个被排除的槽位，返回三路重排后的输出。"""
            keep = [j for j in range(3) if j != self.i]
            self.i += 1
            return np.stack([s[keep[1]], self.spare, s[keep[0]]])

    # 残余为空时一切正常；一旦残余里藏着 extra，这个小声部就不能被当成不存在。
    assert survives_exclusions(s.sum(0), s, s, Witness(np.zeros_like(extra)), rate)
    # 第四个人声在整段录音里很轻，却独占了一个局部词。
    assert not survives_exclusions(s.sum(0) + extra, s, s, Witness(extra), rate)
