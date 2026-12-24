"""拥挤人声总线测试：可选分离器没证据就不许乱跑，pair 修复也不能啃伴奏喵。"""

from types import SimpleNamespace

import numpy as np
import pytest

from bvr import DecompositionConfig
from bvr.audio import MasterAudio
from bvr.decomposer import crowded_vocal_bus as bus
from bvr.separation.variable_count import MODEL_ID, VariableCountSeparator


def test_missing_or_damaged_local_assets_do_not_import_or_fetch_a_model(
    tmp_path, monkeypatch
):
    """验证本地权重缺失或损坏时既不导入模型也不去下载，separate 直接返回 None。"""
    from bvr.separation import variable_count

    model = VariableCountSeparator(tmp_path)
    x = np.ones(32000, dtype="float32")
    assert not model.available and model.separate(x) is None
    folder = tmp_path / MODEL_ID
    folder.mkdir()
    # 放进一份内容不对的配置和权重，模拟损坏的缓存
    (folder / "config.yaml").write_bytes(b"other config")
    (folder / "model.pt").write_bytes(b"other weights")
    monkeypatch.setattr(variable_count, "find_spec", lambda name: object())
    assert model.available and model.separate(x) is None and not model.available


@pytest.mark.parametrize(
    "reason", ["one voice", "sung region", "local music", "stereo", "known count"]
)
def test_no_variable_inference_without_positive_dialogue_evidence(reason, monkeypatch):
    """验证没有正面双人对话证据时（单声、唱段、局部音乐、立体声、已知人数）不走可选分离。"""
    rate = 16000
    rng = np.random.default_rng(32)
    x = rng.normal(0, 0.1, 4 * rate).astype("float32")
    # bed 是压得很低的伴奏，局部音乐场景里塞进一段原幅度的信号
    bed = x * 0.03
    if reason == "local music":
        bed[rate : rate + rate // 6] = x[rate : rate + rate // 6]
    state = SimpleNamespace(
        route="turn_grouping",
        speech_intervals=((0, 4),),
        # 唱段场景标记出一段 vocal_music 区间，用来否决分离
        vocal_music_intervals=((0, 1),) if reason == "sung region" else (),
        unclassified_intervals=(),
        accompaniment_scaled=bed,
    )
    # 模型一旦被调用就判失败，证明这里根本不该走到推理
    model = SimpleNamespace(
        available=True, separate=lambda _: pytest.fail("ran optional separator")
    )
    engine = SimpleNamespace(
        config=DecompositionConfig(
            refine_crowded_speech=True,
            num_speakers=4 if reason == "known count" else -1,
        ),
        _music_first_state=state,
        sample_rate=rate,
        _gallery=None,
        _variable_count=model,
        _blind_separator=model,
        _pair_separator=model,
        _wideband=model,
        _diarizer=object(),
        _semantic=object(),
    )
    samples = np.stack((x, -x), axis=-1) if reason == "stereo" else x[:, None]
    monkeypatch.setattr(
        bus,
        "contains_two_voices",
        lambda *_: (
            False
            if reason == "one voice"
            else pytest.fail("invalid scene reached overlap check")
        ),
    )
    guides = [SimpleNamespace(speaker_id=None, identity_ambiguous=False)]
    assert (
        bus.recover_crowded_bus(
            engine, MasterAudio(samples, rate), x, guides, bed, decoded=x, gain=1.0
        )
        is None
    )


def test_pair_repair_keeps_outside_voices_and_never_queries_the_bed():
    """验证 pair 修复只查询两个声部之和，且不会把伴奏掺进结果。"""
    rate = 16000
    rng = np.random.default_rng(3)
    voices = rng.normal(0, 0.1, (4, rate)).astype("float32")
    dry = voices.sum(0)
    seeds = voices.copy()
    # 前两个 seed 混在一起，总和仍等于 voices[0] + voices[1]
    seeds[0] = 0.9 * voices[0] + 0.1 * voices[1]
    seeds[1] = voices[0] + voices[1] - seeds[0]

    def separate(query):
        """断言查询只包含前两个声部，返回顺序颠倒的两路结果。"""
        np.testing.assert_allclose(query, voices[:2].sum(0), atol=2e-7)
        return voices[[1, 0]]

    gen = bus._repairs(dry, seeds, SimpleNamespace(separate=separate))
    next(gen)
    np.testing.assert_array_equal(next(gen), voices)


def test_quiet_music_cannot_be_spent_on_a_speaker_even_for_one_phrase():
    """验证再轻的伴奏也不能被当成说话人能量花掉，哪怕只丢一句也不行。"""
    rate = 16000
    rng = np.random.default_rng(14)
    speech, bed = rng.normal(0, 0.07, (2, 4 * rate)).astype("float32")
    bed *= 0.04
    mix = speech + bed
    assert bus._quiet_accompaniment(mix, bed, rate)
    assert bus._retains_accompaniment(bed, bed, mix, rate)
    # 抹掉中间 0.5 秒伴奏，就不算保住了伴奏
    erased = bed.copy()
    erased[rate : rate + rate // 2] = 0
    assert not bus._retains_accompaniment(bed, erased, mix, rate)


@pytest.mark.parametrize(
    "problem", [None, "second speaker", "second waveform", "only one half"]
)
def test_merge_requires_the_same_waveform_and_one_audible_person(problem):
    """验证合并要求波形一致且只对应一个可听见的人，各种坏情况都返回 None。"""
    from bvr.decomposer.duplicate_proposal import combine_duplicate

    rate = 16000
    rng = np.random.default_rng(38)
    voices = rng.normal(0, 0.08, (5, rate * 3)).astype("float32")
    a, b = voices[-2:]
    # 后两路是 a、b 的线性混合，合起来刚好还原出它们
    parts = np.stack([*voices[:3], 0.6 * a + 0.11 * b, 0.4 * a - 0.11 * b])
    mix = parts.sum(0)
    # 只让其中一半变成 b，另外一半还是混合体，波形就对不上了
    if problem == "only one half":
        parts[-1, : rate * 3 // 2] = b[: rate * 3 // 2]
        mix = parts.sum(0)

    def segment(signals, offset):
        """本地活动替身：默认只标出第一个人，特定场景再标出第二个人。"""
        labels = np.zeros((1, 150, 3))
        labels[0, :, 0] = 1
        if problem == "second speaker":
            labels[0, 40:70, 1] = 1
        return labels, np.arange(150) * 320, 0.02

    def separate(q):
        """pair 分离替身：正常返回一路静音一路原信号，坏场景返回两路混合。"""
        if problem == "second waveform":
            return np.stack((0.65 * q, 0.35 * q))
        return np.stack((np.zeros_like(q), q))

    e = SimpleNamespace(
        sample_rate=rate,
        _diarizer=SimpleNamespace(local_activity=segment),
        _pair_separator=SimpleNamespace(separate=separate),
    )
    ans = combine_duplicate(e, mix, parts)
    if problem is None:
        np.testing.assert_allclose(ans, voices[:4], atol=6e-8)
    else:
        assert ans is None
