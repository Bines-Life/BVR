"""三路提案除了整体拟合要漂亮，还得拿出独立的局部证据才作数喵。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from bvr import DecompositionConfig, EngineConfig
from bvr.decomposer.phrase_assignment import phrase_blocks, phrase_order
from bvr.decomposer.prototypes import PrototypeMixin
from bvr.decomposer.residual_witness import anchor_strength, corroborated
from bvr.decomposer.types import _SpeechCandidate


def observations():
    """造三路互不相同的声源和三种打乱槽位的视图，返回 (采样率, 声源, 视图列表)。"""
    rate = 1000
    sources = np.random.default_rng(402).normal(size=(3, 32 * 320)).astype("float32")
    # views[0] 是 [2, 0, 1]、views[1] 是 [1, 2, 0]，views[2] 保持原顺序。
    return (
        rate,
        sources,
        [sources[[2, 0, 1]].copy(), sources[[1, 2, 0]].copy(), sources.copy()],
    )


def test_each_phrase_needs_two_independent_full_mixture_witnesses():
    """每个短语至少要有两个独立的整混音见证来背书。"""
    rate, s, views = observations()
    # 一个很短的短语在第 3 个视图里换了槽位；另外两次完整运行和独立声源仍指向原主人。
    where = slice(7 * 320, 8 * 320)
    views[2][[0, 1], where] = s[[1, 0], where]
    assert corroborated(s.sum(0), s, views, rate)
    # 第 1 个视图在同一短语上也说错后，独立见证就只剩一个了。
    views[0][[1, 2], where] = s[[1, 0], where]
    assert not corroborated(s.sum(0), s, views, rate)


def test_consensus_cannot_omit_a_short_word_even_if_all_models_agree():
    """就算所有模型口径一致，共识也不能把一句短词悄悄抹掉。"""
    rate, s, views = observations()
    x = s.sum(0)
    # 在 3~4 个短语位置额外加两份第 2 路声音，x 就不再等于各声源之和。
    x[3 * 320 : 4 * 320] += 2.0 * s[2, 3 * 320 : 4 * 320]
    assert not corroborated(x, s, views, rate)
    # 只给两个视图时，独立见证数量不够。
    assert not corroborated(s.sum(0), s, views[:2], rate)


def test_source_order_never_determines_which_guide_to_subtract():
    """声源顺序绝对不能决定该减掉哪个 guide。"""
    _, s, views = observations()
    assert anchor_strength(s[1], views) > 0.99
    # 掺进别的声源、取反、或者整体放大两倍，都不算和 s[1] 同一个 anchor。
    assert anchor_strength(s[1] + 0.5 * s[0], views) == 0
    assert anchor_strength(-s[1], views) == 0
    assert anchor_strength(s[1] * 2, views) == 0


def test_pause_plan_covers_the_recording_without_cutting_a_word():
    """停顿划分要覆盖整段录音，还不能把一句话从中间切开。"""
    speech = np.ones(13000, dtype="float32")
    # 两段停顿：3000~3600 有 0.6 秒，7100~7350 只有 0.25 秒。
    speech[3000:3600] = 0
    speech[7100:7350] = 0
    assert phrase_blocks(speech, 1000) == [(0, 7100), (7100, 13000)]
    speech[7100:7350] = 1
    assert not phrase_blocks(speech, 1000)  # 剩下那句有十秒多，太长了。
    speech[7500:7700] = 0
    assert not phrase_blocks(speech, 1000)  # 这么短的凹陷不算有效的公共停顿。


def test_phrase_mapping_allows_permutations_but_not_a_new_or_ambiguous_talker():
    """短语映射允许重排，但不能凭空多出新说话人，也不能有歧义。"""
    engine = PrototypeMixin()
    engine.config = DecompositionConfig()
    engine._engine_config = EngineConfig()
    # 用 4 维单位向量当 embedding，每个人正好占一个轴。
    vec = np.eye(4)

    def person(v):
        """按给定 embedding 造一个 1 秒长的假 `_SpeechCandidate`。"""
        return _SpeechCandidate(np.zeros(20), ((0, 1, 1),), v, 1, ())

    a, b, c, d = map(person, vec)
    ref = [a, b, c]
    # [c, a] 只是顺序不同，映射到参考里的 [2, 0]。
    assert phrase_order(engine, [c, a], ref) == [2, 0]
    # d 是没见过的说话人，拒绝。
    assert phrase_order(engine, [a, d], ref) is None
    # a 换成 b、c 的中点向量后跟谁都像，属于歧义，拒绝。
    assert (
        phrase_order(engine, [a, replace(a, embedding=0.7 * (vec[1] + vec[2]))], ref)
        is None
    )
    # 换了 `speaker_id` 或同一个人出现两次，都不行。
    assert phrase_order(engine, [replace(b, speaker_id="other")], ref) is None
    assert phrase_order(engine, [b, b], ref) is None


def test_an_existing_triple_is_tried_first_and_an_unusable_new_triple_cannot_hide_a_pair(
    monkeypatch,
):
    """已有的三路方案优先尝试；不可用的新三路方案也不能把成对方案挡住。"""
    from bvr.decomposer import direct_sources as d

    best = ["A", "B", "C"]
    alternative = ["D", "E", "F"]
    pair = ["A", "B"]
    views = [np.zeros(10)] * 3
    pre = SimpleNamespace(parts=best, checks=0)
    monkeypatch.setattr(d, "direct_sources", lambda *a, **kw: (pre.parts, views))

    def review(*args):
        """打桩的 `residual_triple`：记一笔调用次数，总是返回另一组三路方案。"""
        pre.checks += 1
        return alternative

    monkeypatch.setattr(d, "residual_triple", review)
    proposals = d.source_proposals(None, None, [], 2)
    # 已有三路方案直接放行，不用再花一次 residual 复核。
    assert next(proposals)[0] is best and pre.checks == 0
    assert next(proposals)[0] is alternative
    # 已有方案退化成成对方案时，先给出复核过的三路，再给出成对方案。
    pre.parts = pair
    assert [p for p, _ in d.source_proposals(None, None, [], 2)] == [alternative, pair]


def test_consensus_rejects_one_shift_leaking_the_wrong_source_and_conserves_mix():
    """共识要拒绝那一次把错误声源漏进来的偏移，同时保证混音守恒。"""
    from bvr.decomposer.phrase_fusion import consensus_spectrum

    rng = np.random.default_rng(31)
    true = rng.normal(0, 0.05, (3, 12000)).astype("float32")
    x = true.sum(0)
    # bad 在 2200~7700 把第 2 路漏进了第 1 路，还把第 2 路自己压到 0.3 倍。
    bad = true.copy()
    bad[1, 2200:7700] += 0.70 * true[2, 2200:7700]
    bad[2, 2200:7700] *= 0.30
    found = consensus_spectrum(x, [true, bad, true, true])
    assert np.linalg.norm(found - true) < 1e-5 * np.linalg.norm(true)
    # 就算 residual 和所有视图都漏了能量，三路修正波形加起来也必须等于真实输入，而不是错误混音的中间值。
    found = consensus_spectrum(x, [0.85 * true, 0.94 * bad, 0.88 * true, 0.91 * true])
    assert np.linalg.norm(x - found.sum(0)) < 1e-5 * np.linalg.norm(x)
