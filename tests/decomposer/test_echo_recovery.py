"""要退役一个疑似说话人，得先拿到正面的声学证据才行喵。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from bvr import DecompositionConfig
from bvr.decomposer.echo_evidence import (
    guide_order,
    preserves_echo_guides,
    reflection_exceptions,
)
from bvr.decomposer.echo_filter import EchoPath, estimate_echo
from bvr.decomposer.echo_recovery import _render, recover_echo
from bvr.decomposer.echo_spatial import spatial_fit
from bvr.decomposer.prompted_speech import matches_held_out
from bvr.decomposer.types import _SpeechCandidate


def track(x, i=0, rate=16000):
    """把一段音频包成 `_SpeechCandidate`，用第 `i` 个单位向量当 embedding。"""
    return _SpeechCandidate(
        x, ((0, len(x) / rate, 0.98),), np.eye(3)[i], 0.98, ("fixture",)
    )


def test_detects_signed_echoes_and_rejects_unfiltered_input_or_a_changed_path():
    """验证能检出带符号的延迟抽头，干信号和中途换了回声路径的输入都不算。"""
    r = 16000
    gen = np.random.default_rng(204)
    x = gen.normal(0, 0.07, 6 * r).astype("float32")
    # 乘以逐秒递增的包络，避免整段能量太平
    x *= np.tile(np.linspace(0.2, 1, r), 6)
    path = EchoPath(((1773, 0.37), (3231, -0.25)))
    wet = path.apply(x)
    est = estimate_echo(wet, r)
    assert est is not None and {k for k, _ in est.taps} == {1773, 3231}
    dry = est.invert(wet)
    assert np.linalg.norm(dry - x) < 0.04 * np.linalg.norm(x)
    np.testing.assert_allclose(est.apply(dry), wet, atol=2e-6)
    assert estimate_echo(x, r) is None
    cut = 3 * r
    # 第 3 秒后偷偷换成另一条回声路径，应该整体判为不可拟合
    wet[cut:] = EchoPath(((2410, -0.45),)).apply(x[cut:])
    assert estimate_echo(wet, r) is None


def test_delayed_guide_needs_a_matching_direct_speaker_and_cannot_erase_another():
    """验证延迟 guide 必须有匹配的直达说话人，且 guide 顺序不能把别人挤掉。"""
    r = 16000
    x, y = np.random.default_rng(205).normal(0, 0.06, (2, 4 * r)).astype("float32")
    path = EchoPath(((1600, 0.43),))
    # tail 是 x 经回声后多出来的纯反射部分
    tail = path.apply(x) - x
    assert reflection_exceptions([track(x), track(tail)], x, path, r) == []
    assert reflection_exceptions([track(x), track(y)], x, path, r) is None
    a, b = replace(track(x), speaker_id="a"), replace(track(y, 1), speaker_id="b")
    wet = [replace(a, audio=path.apply(x)), replace(b, audio=path.apply(y))]
    assert preserves_echo_guides([a, b], wet, [a, b], path, r)
    # 把 wet 顺序反过来，guide 对应关系就对不上了
    assert not preserves_echo_guides([a, b], wet[::-1], [a, b], path, r)
    assert guide_order([a], wet[::-1])[0] is wet[0]


def test_different_stereo_source_cannot_hide_in_the_proposed_echo():
    """验证立体声里另一个来源不能被解释成回声尾巴，空间拟合会识破。"""
    r = 16000
    x, y = np.random.default_rng(206).normal(0, 0.06, (2, 5 * r)).astype("float32")
    path = EchoPath(((2123, -0.3),))
    # s 是 x 的直达声加上回声反射部分的混合
    s = 0.5 * x + 0.8 * (path.apply(x) - x)
    assert spatial_fit(s, [track(x)], path, r)
    # 第 2~3 秒混入另一个独立来源 y，就不该再拟合得上
    s[2 * r : 3 * r] += y[2 * r : 3 * r]
    assert not spatial_fit(s, [track(x)], path, r)


def test_reflections_extend_clips_without_wrapping_or_redistributing_other_audio():
    """验证渲染回声会顺带延长 clip，但不会绕回开头，也不动其他区间的音频。"""
    r = 16000
    z = np.zeros(r, dtype="float32")
    # 只在 0.5~0.6 秒有一小段能量
    z[8000:9600] = 0.07
    p = EchoPath(((4000, -0.25),))
    c = replace(track(z), clips=((0.5, 0.6, 0.98),))
    rendered = _render(c, p, r)
    # 4000 采样点的延迟等于 0.25 秒，所以反射 clip 落在 0.75~0.85 秒
    assert [(a, b) for a, b, _ in rendered.clips] == [(0.5, 0.6), (0.75, 0.85)]
    np.testing.assert_array_equal(rendered.audio, p.apply(z))
    assert not np.any(rendered.audio[:8000])


def test_extractor_returning_mix_or_matching_only_the_enrollment_cannot_confirm_two():
    """验证提取器原样返回 mixture 或只贴合注册音频时，都不能据此确认第二个人。"""
    r = 16000
    a, b = np.random.default_rng(207).normal(0, 0.08, (2, 2 * r)).astype("float32")
    c = track(a)

    def fake(mix, reference):
        """作弊的提取器：直接把整段 mixture 当结果吐回来。"""
        assert len(mix) >= 3 * r and len(reference) >= 3 * r
        return mix

    engine = SimpleNamespace(sample_rate=r, _extractor=SimpleNamespace(extract=fake))
    assert not matches_held_out(engine, a + b, [a, b], c, 0, False)
    # 另一种作弊：前段只留 a、后段只留 b，拼起来看着像两个，其实没分离
    engine._extractor = SimpleNamespace(
        extract=lambda mix, reference: np.pad(
            np.concatenate((a[:r], b[r:])), (0, len(mix) - len(a))
        )
    )
    assert not matches_held_out(engine, a + b, [a, b], c, 0, False)


def test_explicit_count_is_respected_before_any_model_is_consulted():
    """验证显式指定人数时先于任何模型调用生效，人数已满就不再尝试回声恢复。"""
    x = np.zeros(16000, dtype="float32")
    engine = SimpleNamespace(
        config=DecompositionConfig(num_speakers=2), sample_rate=16000
    )
    assert recover_echo(engine, SimpleNamespace(channels=1), x, 1.0, [], x) is None
