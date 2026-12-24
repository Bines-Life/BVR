"""验证 gallery 引导的说话人消歧：命名、补全、复核每个环节都得有独立证据才认账喵。

这一组测试用三路频分盲分离器和纯音声纹搭出可控场景，检查引导流程不会因为
某一次分离结果的巧合就把名字安错，或者把没登记的声音弄丢。
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.cli.parser import build_parser
from bvr.config import EngineConfig
from bvr.decomposer.gallery_anchor import (
    _survives_another_removal,
    recover_anchored_group,
)
from bvr.decomposer.gallery_complement import (
    _verify_mask_complement,
    recover_gallery_complement,
)
from bvr.decomposer.gallery_guidance import (
    _attribute_residual,
    _covers_existing,
    _local_owner,
    corroborate_local_names,
)
from bvr.decomposer.gallery_native import recover_native_identities
from bvr.decomposer.gallery_pair import recover_short_gallery_tracks
from bvr.decomposer.gallery_pair_identity import match_complement_tracks
from bvr.decomposer.gallery_peers import confirm_remaining_identity
from bvr.decomposer.gallery_rate import PeelState, recover_rate_crowd, recover_rate_pair
from bvr.decomposer.types import _SpeechCandidate
from bvr.gallery import Gallery

from .helpers import _ThreeBandEmbedder, _tone


def _candidate(audio, origin, embedder):
    """把波形包成整段单 clip、置信度 1.0 的 `_SpeechCandidate`，embedding 交给 embedder 算。"""
    return _SpeechCandidate(
        audio, ((0, len(audio) / 16000, 1.0),), embedder.embed(audio), 1.0, (origin,)
    )


def _engine(tmp_path, *, all_enrolled=True):
    """搭一个带临时 gallery 的假 Decomposer：三路频分盲分离器加三个登记声纹喵。

    `all_enrolled` 为真时把 a、b、c 都登记进 gallery，为假时只登记 a、b。
    """
    engine = object.__new__(Decomposer)
    engine._extractor = None
    engine.config = DecompositionConfig(gallery_guided=True)
    engine._engine_config = engine._identity_config = EngineConfig()
    # 分段器把整段音频当成一个 segment，省得多出边界干扰。
    engine._segmenter = SimpleNamespace(
        segments=lambda audio, _: [
            SimpleNamespace(start_sample=0, end_sample=len(audio))
        ]
    )
    embedder = _ThreeBandEmbedder()
    engine._embedder = engine._identity_embedder = embedder
    gallery = Gallery(
        tmp_path / "demo.sqlite", model_id="tones", model_sha256="test", embedding_dim=3
    )
    # 每个登记的声纹正好占频率三维里的一根轴，对应 220/440/660 Hz 的纯音。
    for owner, vector in zip(
        ("a", "b", "c") if all_enrolled else ("a", "b"), np.eye(3)
    ):
        gallery.upsert_profile(owner, vector)
    engine._gallery = gallery
    # 关掉 music-first 路径，后面都走 gallery 相关的常规分支。
    engine._extract_music_first_speech_tracks = lambda _: None
    engine._analyze_candidate = lambda audio, origin: _candidate(
        audio, origin, embedder
    )
    engine._embed_track = lambda audio, intervals: embedder.embed(audio)
    # 每个窗口都包含同样的三个频率源，只是分离器的增益和极性随便给；
    # 再在窗口之间交替地翻转通道顺序。
    calls = []

    def separate(chunk):
        """假盲分离器：按 330/550 Hz 把频谱切成三段各乘增益，偶数次调用时反序输出。"""
        spectrum = np.fft.rfft(chunk)
        freq = np.fft.rfftfreq(len(chunk), 1 / 16000)
        # 三个频带：<330 Hz、330~550 Hz、>=550 Hz；增益 -2、4、0.5 让幅度和极性都不一致。
        bands = [freq < 330, (freq >= 330) & (freq < 550), freq >= 550]
        stems = [
            np.fft.irfft(spectrum * band, n=len(chunk)).astype("float32") * gain
            for band, gain in zip(bands, (-2.0, 4.0, 0.5))
        ]
        calls.append(len(chunk))
        return stems[::-1] if len(calls) % 2 else stems

    engine._blind_separator = SimpleNamespace(separate=separate, num_sources=3)
    return engine


def test_gallery_guidance_is_opt_in_and_requires_gallery():
    """gallery 引导默认关闭，而且没提供 gallery 时不许打开。"""
    args = build_parser().parse_args(
        ["decompose", "mix.wav", "--out", "out", "--gallery", "voices.sqlite"]
    )
    # 只给 `--gallery` 不会自动开启 gallery_guided，配置默认值也是关的。
    assert not args.gallery_guided and not DecompositionConfig().gallery_guided
    with pytest.raises(ValueError, match="--gallery"):
        Decomposer(DecompositionConfig(gallery_guided=True))


def test_remaining_name_requires_two_distinct_voices_after_each_subtraction(
    tmp_path, monkeypatch
):
    """剩下的那个名字，要求每次减掉一路之后都还能验出两个不同的声音。"""
    engine = _engine(tmp_path)
    engine._gallery.upsert_profile("a", np.eye(3)[0], threshold=0.95, replace=True)
    snapshot = engine._gallery.search_snapshot()
    # 把每个 profile 的 enrollment 复制一份，凑出「重复登记」的样本。
    samples = tuple((row["id"], vec) for row, vec in snapshot.profiles)
    gallery = replace(snapshot, enrollments=samples + samples)
    tracks = [
        _candidate(_tone(f, 0.1, 2), "blind", engine._embedder) for f in (220, 440, 660)
    ]
    a, b, c = tracks
    # b、c 已经有名字，只有 a 匿名；再把 a 的声纹改成 [0.8, 0.6, 0] 这种带点 b 味道的向量。
    b.speaker_id, c.speaker_id = "b", "c"
    mixture = a.audio + b.audio + c.audio
    engine._track_identity_embedding = lambda tr: (
        np.array([0.8, 0.6, 0]) if tr is a else tr.embedding
    )
    corrupt_last = False
    calls = []

    def separate(_, mix, band, *, alternate):
        """假 `rate_masks`：只留和 mix 内积超过自身能量一半的轨道，再倒序返回。"""
        present = [tr for tr in tracks if mix @ tr.audio > (tr.audio @ tr.audio) / 2]
        calls.append([tr.speaker_id for tr in present])
        if corrupt_last and len(present) == 2 and present[-1] is c:
            return [a, a]  # 剩下的那个已知声音没有独立通道，拿 a 来顶包。
        return [replace(tr) for tr in present[::-1]]

    monkeypatch.setattr("bvr.decomposer.gallery_peers.rate_masks", separate)
    confirmed = confirm_remaining_identity(engine, gallery, mixture, tracks)
    assert confirmed is not None and [tr.speaker_id for tr in confirmed] == [
        "a",
        "b",
        "c",
    ]
    # 第一次看到完整的 a、b、c；之后分别去掉 c 和 b，剩下的两路仍要能验出不同的人。
    assert calls == [[None, "b", "c"], [None, "b"], [None, "c"]]
    assert confirmed[0].audio is a.audio and confirmed[1] is b and confirmed[2] is c
    assert confirmed[0].identity_score >= 0.95 and a.speaker_id is None
    # 减完只剩 a 的两份、enrollment 没重复登记、或者总共只剩 2 路，都不予确认。
    corrupt_last = True
    assert confirm_remaining_identity(engine, gallery, mixture, tracks) is None
    assert confirm_remaining_identity(engine, snapshot, mixture, tracks) is None
    assert (
        confirm_remaining_identity(engine, gallery, a.audio + b.audio, [a, b]) is None
    )


@pytest.mark.parametrize(
    "condition,accepted",
    [
        ("one_weak_target", True),
        ("only_original_strong", False),
        ("weak_peer", False),
        ("extra_target_pair_channel", False),
        ("extra_strong_pair_channel", False),
        ("wrong_target", False),
        ("personal_cutoff", False),
    ],
)
def test_peer_consensus_requires_identity_after_omitting_each_mixture(
    tmp_path, monkeypatch, condition, accepted
):
    """peer 共识要求在去掉任意一路之后仍认得出身份，只有一种条件允许通过。"""
    engine = _engine(tmp_path)
    if condition == "personal_cutoff":
        # 给 a 单独设一个 0.9 的个人阈值，让原本够用的相似度不再过关。
        engine._gallery.set_threshold("a", 0.9)
    snapshot = engine._gallery.search_snapshot()
    samples = tuple((row["id"], vec) for row, vec in snapshot.profiles)
    gallery = replace(snapshot, enrollments=samples + samples)
    tracks = [
        _candidate(_tone(f, 0.1, 2), "blind", engine._embedder) for f in (220, 440, 660)
    ]
    a, b, c = tracks
    b.speaker_id, c.speaker_id = "b", "c"
    engine._track_identity_embedding = lambda tr: tr.embedding
    # weak 和 a 的登记向量 [1, 0, 0] 余弦只有 0.72 左右，反序后则更像 c。
    weak = np.array([0.72, 0.695, 0.0])

    def separate(_, mix, band, *, alternate):
        """按 condition 制造坏情况：弱目标、只有原始证据强、弱对端、多出一条通道等。"""
        present = [tr for tr in tracks if mix @ tr.audio > (tr.audio @ tr.audio) / 2]
        result = []
        for tr in present:
            vector = tr.embedding
            if (
                tr is a
                and len(present) == 2
                and (present[-1] is c or condition == "only_original_strong")
            ):
                vector = weak[::-1] if condition == "wrong_target" else weak
            if tr is c and len(present) == 2 and condition == "weak_peer":
                vector = weak[::-1]
            result.append(replace(tr, embedding=vector))
        if len(present) == 2 and (
            (condition == "extra_target_pair_channel" and present[-1] is c)
            or (condition == "extra_strong_pair_channel" and present[-1] is b)
        ):
            result.append(c if present[-1] is b else b)
        return result

    monkeypatch.setattr("bvr.decomposer.gallery_peers.rate_masks", separate)
    result = confirm_remaining_identity(
        engine, gallery, a.audio + b.audio + c.audio, tracks
    )
    if accepted:
        # 通过时 a 会以 peer_consensus 来源补上名字，波形保持原样。
        assert [tr.speaker_id for tr in result] == ["a", "b", "c"]
        assert result[0].origins[-1] == "gallery:peer_consensus"
        assert result[0].audio is a.audio
    else:
        assert result is None


def test_native_fragment_join_requires_shared_waveform_and_enrollment(
    tmp_path, monkeypatch
):
    """原生片段要合并，必须共享同一段波形并且登记过同一个 gallery owner。"""
    engine = _engine(tmp_path)
    snapshot = engine._gallery.search_snapshot()
    samples = tuple((row["id"], vector) for row, vector in snapshot.profiles)
    # enrolled 是每个 profile 重复登记两次的 gallery，snapshot 则保持原样。
    enrolled = replace(snapshot, enrollments=samples + samples)
    part = _tone(220, 0.1, 1.2)
    silence = np.zeros_like(part)
    origin = "sepformer:sepformer_3mix"
    # left = [part, part, silence]，right = [part, silence, part]，两段共享前 1.2 秒的 part。
    left = _candidate(np.concatenate((part, part, silence)), origin, engine._embedder)
    right = _candidate(np.concatenate((part, silence, part)), origin, engine._embedder)
    peer = replace(
        _candidate(_tone(660, 0.1, 3.6), origin, engine._embedder), speaker_id="c"
    )

    def vector(tr):
        """打桩的 identity embedding：用中段和末段的能量差当第二维，区分两个片段。"""
        # 两个片段共享同一个 gallery owner，但保留了足够的音色细节，
        # 通道顺序被打乱时也能分别对齐。
        if tr.embedding[2] == 1:
            return tr.embedding
        _, middle, end = np.split(tr.audio, 3)
        balance = np.linalg.norm(middle) - np.linalg.norm(end)
        return np.array([1.0, 0.5 * np.sign(balance), 0.0])

    engine._track_identity_embedding = vector

    def recover(pieces, profiles):
        """把 `rate_masks` 打桩成反序返回 pieces，再跑一次 `recover_native_identities`。"""
        monkeypatch.setattr(
            "bvr.decomposer.gallery_native.rate_masks", lambda *a, **kw: pieces[::-1]
        )
        return recover_native_identities(
            engine, sum(t.audio for t in pieces), pieces, profiles
        )

    tracks = [left, right, peer]
    merged = recover(tracks, enrolled)
    # 两个片段拼回一条 3.6 秒的 a，peer 保留 c，原片段对象不会被就地改名。
    assert merged is not None and [tr.speaker_id for tr in merged] == ["a", "c"]
    np.testing.assert_allclose(merged[0].audio, left.audio + right.audio, atol=1e-6)
    assert left.speaker_id is right.speaker_id is None
    # 只用没有重复登记样本的 snapshot 时，合并失败；把 right 的波形取反后不再共享波形，也失败。
    assert recover(tracks, snapshot) is None
    different = replace(right, audio=np.concatenate((-part, silence, part)))
    assert recover([left, different, peer], enrolled) is None
    # 配置明确指定 3 个说话人时，不允许再合并成 2 个。
    engine.config = replace(engine.config, num_speakers=3)
    assert recover(tracks, enrolled) is None


def test_rival_estimate_confirms_one_registered_voice_and_retains_the_outsider(
    tmp_path,
):
    """对手模型给出的估计要能确认一位登记过的人，同时把没登记的 outsider 留下来。"""
    engine = _engine(tmp_path, all_enrolled=False)
    first, second = [_tone(f, 0.1, 3.0) for f in (220, 660)]
    speech = first + second
    profiles = engine._gallery.search_snapshot()
    # extractor 故意返回 -2 倍参考（反相放大），逼上层靠相关性而不是幅度认人。
    engine._extractor = SimpleNamespace(extract=lambda _, ref: -2 * ref)
    result = recover_short_gallery_tracks(engine, speech, [], profiles)
    assert result is not None
    tracks, residual = result
    # 只有 a 登记过（220 Hz），660 Hz 的 second 没有主人，只能匿名留下。
    assert {c.speaker_id for c in tracks} == {"a", None}
    for track in tracks:
        ref = first if track.speaker_id else second
        assert np.corrcoef(track.audio, ref)[0, 1] > 0.99
    np.testing.assert_allclose(
        sum(c.audio for c in tracks) + residual, speech, atol=1e-7
    )
    # 换成 mix - ref 这种互补提取，结论不变，但 origins 变成 gallery_rate_pair。
    engine._extractor = SimpleNamespace(extract=lambda mix, ref: mix - ref)
    alternate = recover_short_gallery_tracks(engine, speech, [], profiles)
    assert alternate is not None
    assert all(c.origins == ("sepformer:gallery_rate_pair",) for c in alternate[0])
    assert {c.speaker_id for c in alternate[0]} == {"a", None}
    # 非整段长度的窗口只返回 chunk 本身加两条零声道，分离器等于没干活，结果必须拒绝。
    separate = engine._blind_separator.separate
    engine._blind_separator.separate = lambda chunk: (
        separate(chunk)
        if len(chunk) == len(speech)
        else (chunk, np.zeros_like(chunk), np.zeros_like(chunk))
    )
    assert recover_short_gallery_tracks(engine, speech, [], profiles) is None


def test_native_name_follows_the_same_waveform_at_both_rates(tmp_path, monkeypatch):
    """原生名字要跟着同一段波形走，两个采样率下槽位顺序不同也一样。"""
    engine = _engine(tmp_path)
    snapshot = engine._gallery.search_snapshot()
    origin = "sepformer:sepformer_3mix"
    # first 是 220 Hz 加一点 3100 Hz 的细节；second 是已命名 b 的 440 Hz；另有 6100 Hz 的高频旁路。
    first = _candidate(
        _tone(220, 0.1, 2) + _tone(3100, 0.04, 2), origin, engine._embedder
    )
    second = replace(
        _candidate(_tone(440, 0.1, 2), origin, engine._embedder), speaker_id="b"
    )
    high = _tone(6100, 0.03, 2)
    speech = first.audio + second.audio + high

    def recover(alternate):
        """把 `rate_masks` 打桩成给定顺序，再跑 `recover_native_identities`。"""
        monkeypatch.setattr(
            "bvr.decomposer.gallery_native.rate_masks", lambda *a, **kw: alternate
        )
        return recover_native_identities(engine, speech, [first, second], snapshot)

    # 通道反序时，first 被认成 a，多出来的差异部分正好是高频旁路 high；second 原样保留 b。
    identified = recover([second, first])
    assert identified is not None and identified[0].speaker_id == "a"
    assert identified[1] is second and first.speaker_id is None
    assert np.corrcoef(identified[0].audio - first.audio, high)[0, 1] > 0.98
    # 两个槽位都给出 second 时，验证不过。
    assert recover([second, second]) is None


def test_two_rate_views_can_retire_only_an_unsupported_name_on_the_same_waveform(
    tmp_path, monkeypatch
):
    """两个 rate 视图只能撤掉同一段波形上那个站不住脚的名字。"""
    engine = _engine(tmp_path)
    # 新 gallery：a、b、c 都带第 0 维 0.8，再各自带自己的一维 0.6。
    gallery = Gallery(
        tmp_path / "cohort.sqlite",
        model_id="cohort",
        model_sha256="test",
        embedding_dim=5,
    )
    for i, name in enumerate(("a", "b", "c"), 1):
        v = np.zeros(5)
        v[0], v[i] = 0.8, 0.6
        gallery.upsert_profile(name, v)
    snapshot = gallery.search_snapshot()
    engine._track_identity_embedding = lambda track: track.embedding
    first, second = [
        _candidate(_tone(f, 0.1, 2), "blind", engine._embedder) for f in (220, 440)
    ]
    # first 的声纹精确指向 a；second 单独看最像 c（0.63），但 prior 把它的 embedding 挪成了 b（0.63）。
    first.embedding = np.array([0.8, 0.6, 0, 0, 0])
    second.embedding = np.array([0.6, 0, 0, 0.25, 0.76])
    prior = replace(second, embedding=np.array([0.6, 0, 0.25, 0, 0.76]))
    engine._assign_known_identities([prior], snapshot=snapshot)
    assert prior.speaker_id == "b"
    monkeypatch.setattr(
        "bvr.decomposer.gallery_rate.rate_masks",
        lambda *args, **kwargs: [second, first],
    )

    def recover(old):
        """给定旧 track 跑一遍 `recover_rate_pair`，并关闭 turn 合并。"""
        return recover_rate_pair(
            engine,
            snapshot,
            first.audio + second.audio,
            [first, second],
            [old],
            np.empty(0),
            allow_turn_merges=False,
        )

    result = recover(prior)
    assert result is not None
    tracks, residual = result
    # second 的波形和 old 相同，可新视图不支持 b，只能退成匿名的 outsider，残差归零。
    assert {c.speaker_id for c in tracks} == {"a", None}
    outsider = next(c for c in tracks if c.speaker_id is None)
    assert outsider.identity_ambiguous and outsider.identity_score is None
    np.testing.assert_array_equal(outsider.audio, second.audio)
    np.testing.assert_allclose(residual, 0, atol=1e-7)
    assert prior.speaker_id == "b"
    # 旧 track 的 embedding 或波形只要和当前对不上，一律拒绝。
    assert recover(replace(prior, embedding=np.array([0.8, 0, 0.6, 0, 0]))) is None
    assert recover(replace(prior, audio=first.audio)) is None


def test_turn_coverage_respects_slice_boundaries_and_detects_a_missing_voice(tmp_path):
    """turn 覆盖检查要守住 slice 边界，而且能发现少了一个人的声音。"""
    engine = _engine(tmp_path)
    voices = [
        _candidate(_tone(f, 0.1, 2), "test", engine._embedder) for f in (220, 440)
    ]
    # short 只保留 voices[0] 的前 0.15 秒（2400 采样），clip 也只标到 0.15 秒。
    short = _candidate(voices[0].audio.copy(), "turn", engine._embedder)
    short.audio[2400:] = 0
    short.clips = ((0, 0.15, 1.0),)
    # 不按 clip 对齐时，short 解释不了整条 voices[0]；对齐到 clip 就行。
    assert not _covers_existing([short], voices, 16000)
    assert _covers_existing([short], voices, 16000, align_to_clips=True)
    # 只剩 voices[1]（440 Hz）时，怎么解释都对不上。
    assert not _covers_existing([short], voices[1:], 16000, align_to_clips=True)

    # Crosstalk gating 会在单个 clip 里把好几个音节压低。
    gated = replace(voices[0], audio=voices[0].audio.copy())
    gated.audio.reshape(-1, 1600)[::2] = 0
    # 整段看能量差太多；换成 0.1 秒的增益窗来分段比较，就允许这种局部衰减。
    assert not _covers_existing([gated], voices, 16000)
    assert _covers_existing([gated], voices, 16000, gain_window_seconds=0.1)
    assert not _covers_existing([gated], voices[1:], 16000, gain_window_seconds=0.1)


@pytest.mark.parametrize("earlier", [False, True])
def test_remove_anonymous_anchor_before_matching_residual_group(
    tmp_path, monkeypatch, earlier
):
    """匿名 anchor 要先摘掉再去匹配残余组；`earlier` 决定残余里是否已经包含第四个声音。"""
    engine = _engine(tmp_path)
    gallery = Gallery(
        tmp_path / "group.sqlite", model_id="unit", model_sha256="test", embedding_dim=5
    )
    for name, prototype in zip("abcd", np.eye(5)):
        gallery.upsert_profile(name, prototype)
    snapshot = gallery.search_snapshot()
    engine._track_identity_embedding = lambda track: track.embedding
    # 五条不同频率的纯音两两正交，方便用内积直接算出每条轨道的 embedding。
    waves = np.stack([_tone(hz, 0.08, 2) for hz in (200, 400, 600, 800, 1000)])

    def track(audio, origin="test"):
        """用音频和五条纯音的内积（归一化后）当 embedding，再包成 `_SpeechCandidate`。"""
        embedding = np.abs(waves @ audio)
        return _SpeechCandidate(
            audio,
            ((0.0, 2.0, 1.0),),
            embedding / np.linalg.norm(embedding),
            1.0,
            (origin,),
        )

    a, b, c, d, anonymous = waves
    left = a + b + c
    # 原始 track 是 [anonymous, a+b, c]，打乱后的顺序交给 PeelState；earlier 时 d 已经被提前剥出来。
    original = [track(anonymous), track(a + b), track(c)]
    state = PeelState(
        left + anonymous, original, original[::-1], {"d": d} if earlier else {}
    )
    mixture = state.residual + d if earlier else state.residual
    previous = [track(anonymous), track(b + c)]
    calls = []

    def masks(_engine, residual, band, *, alternate):
        """假 `rate_masks`：确认 residual 正好是 a+b+c，然后交替按两种顺序还回三路。"""
        np.testing.assert_allclose(residual, left, atol=1e-7)
        calls.append(alternate)
        return [track(y) for y in ((b, c, a) if alternate else (a, b, c))]

    monkeypatch.setattr("bvr.decomposer.gallery_anchor.rate_masks", masks)
    monkeypatch.setattr(
        "bvr.decomposer.gallery_anchor._analyze_local_track",
        lambda _, y, origin: track(y, origin),
    )
    result = recover_anchored_group(
        engine, snapshot, mixture, [state], previous, np.empty(0), 5
    )
    # 两种 alternate 顺序各验证一次；earlier 时多出一个 d，否则匿名的那份保留。
    assert result is not None and calls == [False, True]
    tracks, residual = result
    assert {t.speaker_id for t in tracks} == (
        {None, "a", "b", "c", "d"} if earlier else {None, "a", "b", "c"}
    )
    assert next(t for t in tracks if t.speaker_id is None).identity_ambiguous
    np.testing.assert_allclose(residual, 0, atol=1e-7)
    # 另一条预先存在、还带着已知名字的波形，不能被它顶掉。
    assert (
        recover_anchored_group(
            engine,
            snapshot,
            mixture,
            [state],
            [previous[0], replace(track(b), speaker_id="c")],
            np.empty(0),
            5,
        )
        is None
    )
    # 直接给 previous[0] 安上名字 d 之后，同样不接受。
    previous[0].speaker_id = "d"
    assert (
        recover_anchored_group(
            engine, snapshot, mixture, [state], previous[:1], np.empty(0), 5
        )
        is None
    )


def test_new_guest_must_reappear_after_subtracting_a_named_peer(tmp_path, monkeypatch):
    """新来的 guest 在减掉一位已命名的 peer 之后，必须还能再次露脸。"""
    engine = _engine(tmp_path, all_enrolled=False)
    snapshot = engine._gallery.search_snapshot()
    guest = _candidate(_tone(660, 0.1, 2), "test", engine._embedder)
    # peer 是 440 Hz 混进 0.3 倍 guest，已命名 b；louder 是 220 Hz 的 a。
    peer = _candidate(_tone(440, 0.1, 2) + 0.3 * guest.audio, "test", engine._embedder)
    louder = _candidate(_tone(220, 0.3, 2), "test", engine._embedder)
    louder.speaker_id = "a"
    peer.speaker_id = "b"
    # rendered_peer 是实际渲染出来的 peer（0.8 倍），和拿来分离的 peer 不同。
    rendered_peer = replace(peer, audio=0.8 * peer.audio)
    tracks = [louder, rendered_peer, guest]
    views = [
        (louder, louder, louder),
        (peer, peer, rendered_peer),
        (guest, guest, guest),
    ]
    rest = louder.audio + peer.audio + guest.audio
    observations = []

    def masks(_engine, residual, band, *, alternate):
        """假 `rate_masks`：先确认 residual 只剩 louder+guest，再依次弹出预设的观测。"""
        np.testing.assert_allclose(residual, louder.audio + guest.audio, atol=1e-7)
        return observations.pop(0)

    monkeypatch.setattr("bvr.decomposer.gallery_anchor.rate_masks", masks)
    # 两次都还能看到 guest 就通过；第二次只看到 peer、guest 不见了就拒绝。
    observations.extend([[guest], [guest]])
    assert _survives_another_removal(engine, snapshot, tracks, views, rest, np.empty(0))
    observations.extend([[guest], [peer]])
    assert not _survives_another_removal(
        engine, snapshot, tracks, views, rest, np.empty(0)
    )


def test_assembled_name_competes_with_individual_enrollments(tmp_path):
    """拼装出来的名字要和一条条 enrollment 一起竞争，快照之后改登记不算数。"""
    engine = _engine(tmp_path)
    engine._track_identity_embedding = lambda track: track.embedding
    gallery = engine._gallery

    def direction(angle):
        """把角度（度）转成 xy 平面上的单位向量，z 恒为 0。"""
        angle = np.deg2rad(angle)
        return np.array([np.cos(angle), np.sin(angle), 0])

    def register(name, prototype, examples):
        """给某个名字设原型方向，再额外挂上一条条 enrollment 样本。"""
        gallery.upsert_profile(
            name,
            direction(prototype),
            replace=True,
            enrollments=[
                {"embedding": direction(d), "duration_seconds": 2, "quality_score": 1}
                for d in examples
            ],
        )

    # a 在 0°，b 在 180°，c 原型在 -15° 但挂了 -30° 和 0° 两条 enrollment 样本。
    register("a", 0, [0, 0])
    register("b", 180, [180, 180])
    register("c", -15, [-30, 0])
    old = gallery.search_snapshot(include_enrollments=True)
    # source 的声纹指向 55°，最接近 a 的 0° 原型；c 的 0° 样本在后面制造竞争。
    source = _candidate(
        _tone(220, 0.1, 2), "sepformer:gallery_guided", engine._embedder
    )
    source.embedding = direction(55)
    engine._assign_known_identities([source], snapshot=old)
    assert source.speaker_id == "a"
    track = replace(source)
    # 快照之后再改 c 的 enrollment：用旧快照复核仍按旧样本投票，`track` 的命名被撤销。
    register("c", -15, [-15, -15])
    assert corroborate_local_names(engine, old, [track]) == 1
    assert track.speaker_id is track.display_name is track.identity_score is None
    assert (
        track.identity_ambiguous
        and track.audio is source.audio
        and track.clips == source.clips
    )
    # 重新拍快照（c 的样本离 source 更远了），a 的名字就保得住，返回 0 表示一条都没撤。
    for snap in [
        gallery.search_snapshot(),
        gallery.search_snapshot(include_enrollments=True),
    ]:
        assert corroborate_local_names(engine, snap, [source]) == 0
    # 来源不是本模块单独导出的轨道时直接跳过复核，也不算撤销。
    assert (
        corroborate_local_names(engine, old, [replace(source, origins=("blind",))]) == 0
    )
    register("c", -15, [-30, 0])
    gallery.set_threshold("a", 0.55)
    # c 的样本改回 -30°/0°，再给 a 设自定义阈值 0.55；带自定义阈值的候选直接跳过，返回 0。
    assert (
        corroborate_local_names(
            engine, gallery.search_snapshot(include_enrollments=True), [source]
        )
        == 0
    )


def test_competing_name_can_be_reserved_only_by_an_independently_confirmed_peer(
    tmp_path,
):
    """有竞争的名字，只能由另一位已被独立确认的 peer 来守住。"""
    engine = _engine(tmp_path)
    engine._track_identity_embedding = lambda c: c.embedding
    gallery = Gallery(
        tmp_path / "pair.sqlite", model_id="unit", model_sha256="test", embedding_dim=5
    )
    for name, vector in zip("abc", np.eye(5)):
        gallery.upsert_profile(name, vector)
    snapshot = gallery.search_snapshot()

    def track(hz, vector):
        """用给定向量归一化后的当 embedding，造一条对应频率的 2 秒轨道。"""
        audio = _tone(hz, 0.1, 2.0)
        embedding = np.asarray(vector, dtype=np.float32)
        return _SpeechCandidate(
            audio,
            ((0.0, 2.0, 1.0),),
            embedding / np.linalg.norm(embedding),
            1.0,
            ("test",),
        )

    # a 指向 a；b 和 contaminated 都是 440 Hz，但 contaminated 掺了 a 的成分，单看最像 a。
    a = track(220, [0.8, 0, 0, 0.6, 0])
    b = track(440, [0, 0.82, 0, 0, 0.57])
    contaminated = track(440, [0.64, 0.56, 0, 0, 0.52])
    assert snapshot.search(contaminated.embedding, top_k=1)[0]["speaker_id"] == "a"
    previous = [b, replace(a, speaker_id="a")]
    # 不论 a、contaminated 分在左还是右，结果都是 [a, b]，b 的分数就来自它自己的那一维。
    for left, right in (([a, b], [a, contaminated]), ([a, contaminated], [a, b])):
        result = match_complement_tracks(engine, snapshot, previous, left, right)
        assert result is not None and [c.speaker_id for c in result] == ["a", "b"]
        assert result[1].identity_score == pytest.approx(b.embedding[1])
    assert b.speaker_id is None
    # 换成冒充者 impostor 时拒绝；previous 里两条都是同一个 a 时也拒绝。
    impostor = track(440, [0.96, 0.14, 0, 0, 0.25])
    assert (
        match_complement_tracks(engine, snapshot, previous, [a, b], [a, impostor])
        is None
    )
    assert (
        match_complement_tracks(engine, snapshot, [a, a], [a, b], [a, contaminated])
        is None
    )


def test_named_complement_must_be_reproduced_by_extraction_and_protect_a_quiet_third_voice(
    tmp_path,
):
    """命名补集必须能被 extractor 复现，还要保住那个很轻的第三人声。"""
    engine = _engine(tmp_path)
    snapshot = engine._gallery.search_snapshot()
    # a、b 是 0.1 振幅的 220/440 Hz，c 是只有 0.01 的 660 Hz 轻声。
    a, b, c = [
        _candidate(_tone(hz, level, 2.0), "test", engine._embedder)
        for hz, level in ((220, 0.1), (440, 0.1), (660, 0.01))
    ]
    old = replace(a, speaker_id="a")
    mixture = a.audio + b.audio
    # leakage 是 0.1 倍 mixture 的候选，混在 masks 里当干扰项。
    leakage = _candidate(0.1 * mixture, "test", engine._embedder)

    def extract(x, reference):
        """假 extractor：要求 reference 就是 b，然后只还 0.7 倍的 b。"""
        np.testing.assert_array_equal(reference, b.audio)
        return 0.7 * reference

    engine._extractor = SimpleNamespace(extract=extract)
    candidates = [replace(a), replace(b)]
    result = _verify_mask_complement(
        engine, snapshot, mixture, old, [leakage, b, a], candidates
    )
    assert result is not None
    tracks, residual = result
    assert [t.speaker_id for t in tracks] == ["a", "b"]
    np.testing.assert_allclose(
        tracks[0].audio + tracks[1].audio + residual, mixture, atol=1e-7
    )
    # masks 换成 [c, b, a]：c 是 660 Hz 的轻声第三人，结果必须被拒绝。
    assert (
        _verify_mask_complement(engine, snapshot, mixture, old, [c, b, a], candidates)
        is None
    )
    # extractor 不管传什么参考都返回 a.audio，和要求的参考对不上，同样拒绝。
    engine._extractor = SimpleNamespace(extract=lambda *_: a.audio)
    assert (
        _verify_mask_complement(
            engine, snapshot, mixture, old, [leakage, b, a], candidates
        )
        is None
    )


def test_remainder_can_win_a_weak_name_from_an_anchor_without_losing_its_waveform(
    tmp_path, monkeypatch
):
    """剩下的残余可以凭一个弱的 anchor 拿到名字，但波形一点都不能丢。"""
    engine = _engine(tmp_path)
    gallery = Gallery(
        tmp_path / "competition.sqlite",
        model_id="test",
        model_sha256="test",
        embedding_dim=5,
    )
    for i, name in enumerate("abc", 1):
        vector = np.zeros(5)
        vector[0], vector[i] = 0.8, 0.6
        gallery.upsert_profile(name, vector)
    profiles = gallery.search_snapshot()
    first, second = [_tone(f, 0.1, 3) for f in (220, 440)]
    mix = first + second
    exact = np.array([0.8, 0, 0.6, 0, 0])
    similar = np.array([0.6, 0, 0.25, 0, 0.76])
    similar /= np.linalg.norm(similar)
    # 来源是 strong、或者波形更像 second 时给 exact（偏 b），其余给 similar（偏别的名字）。
    engine._track_identity_embedding = lambda c: (
        exact
        if c.origins == ("strong",) or c.audio @ second > c.audio @ first
        else similar
    )
    candidate = lambda audio: _candidate(audio, "blind", engine._embedder)
    # native 把 second 拆成 0.8 和 0.2 两段；alternative 是 [second, first] 的另一种排布。
    native = [candidate(first), candidate(second * 0.8), candidate(second * 0.2)]
    alternative = [candidate(second), candidate(first)]
    monkeypatch.setattr(
        "bvr.decomposer.gallery_complement.rate_masks", lambda *a, **k: alternative
    )
    old = replace(native[0], speaker_id="b")
    previous = [old, candidate(second * 0.2)]
    result = recover_gallery_complement(
        engine, profiles, mix, native, previous, np.empty(0)
    )
    # 波形是 second 的那条拿回 b 的名字（0.8+0.2 拼回 1.0），first 只能匿名；old 不被就地修改。
    assert result is not None
    tracks, residual = result
    named = next(c for c in tracks if c.speaker_id == "b")
    unknown = next(c for c in tracks if c.speaker_id is None)
    assert np.corrcoef(named.audio, second)[0, 1] > 0.99
    np.testing.assert_array_equal(unknown.audio, first)
    assert unknown.identity_ambiguous and unknown.identity_score is None
    assert old.speaker_id == "b" and native[0].speaker_id is None
    np.testing.assert_allclose(named.audio + unknown.audio + residual, mix, atol=1e-7)
    # old 的来源变成 strong 时复核不过；alternative 两条都是 first、拼不出 second 时也不过。
    previous[0] = replace(old, origins=("strong",))
    assert (
        recover_gallery_complement(engine, profiles, mix, native, previous, np.empty(0))
        is None
    )
    previous[0] = old
    alternative[:] = [candidate(first), candidate(first)]
    assert (
        recover_gallery_complement(engine, profiles, mix, native, previous, np.empty(0))
        is None
    )


def test_rejoin_a_split_registered_voice_only_if_a_second_render_confirms_it(
    tmp_path, monkeypatch
):
    """被切开的已登记声音，只有在第二次渲染也确认时，才允许重新拼回去。"""
    engine = _engine(tmp_path, all_enrolled=False)
    engine.config = DecompositionConfig(gallery_guided=True, num_speakers=2)
    other, registered = [_tone(f, 0.1, 3.0) for f in (660, 220)]
    # first 是 registered 的前半段，registered - first 正好是后半段。
    first = registered.copy()
    first[len(first) // 2 :] = 0

    def candidate(audio):
        """把波形包成 origin 为 native 的候选。"""
        return _candidate(audio, "native", engine._embedder)

    survivor = candidate(other)
    # native 视图把 registered 切成两段，加上 other 共三条；alternate 视图直接给出拼好的两条。
    native = [candidate(first), survivor, candidate(registered - first)]
    alternate = [candidate(registered), survivor]
    monkeypatch.setattr(
        "bvr.decomposer.gallery_pair.rate_masks", lambda *a, **k: native
    )
    monkeypatch.setattr(
        "bvr.decomposer.gallery_rate.rate_masks", lambda *a, **k: alternate
    )
    profiles = engine._gallery.search_snapshot()

    def recover(old):
        """用给定的旧轨道列表跑一遍 `recover_short_gallery_tracks`。"""
        return recover_short_gallery_tracks(engine, registered + other, [old], profiles)

    result = recover(survivor)
    assert result is not None
    tracks, residual = result
    # registered 拼回并认成 a，other 没登记只能匿名，两条轨道都带 rejoined_voice 来源。
    assert {c.speaker_id for c in tracks} == {"a", None}
    assert all("gallery:rejoined_voice" in c.origins for c in tracks)
    assert (
        np.corrcoef(next(c.audio for c in tracks if c.speaker_id), registered)[0, 1]
        > 0.99
    )
    np.testing.assert_allclose(
        sum(c.audio for c in tracks) + residual, registered + other, atol=1e-7
    )
    # 幸存轨道本身已经叫 a 时不再拼接；第二个 rate 下两段仍各占一条通道时也拒绝。
    assert recover(replace(survivor, speaker_id="a")) is None
    alternate[:] = native
    assert recover(survivor) is None


def test_brief_rival_with_two_similar_gallery_matches_can_keep_an_anonymous_track(
    tmp_path,
):
    """短暂的对手和 gallery 里两个名字都像时，可以留着它当匿名轨道。"""
    engine = _engine(tmp_path, all_enrolled=False)
    # 再加两个都贴着第三维的名字，brief 会同时像它们。
    engine._gallery.upsert_profile("similar1", np.array([0.1, 0.0, 0.99]))
    engine._gallery.upsert_profile("similar2", np.array([0.0, 0.1, 0.99]))
    profiles = engine._gallery.search_snapshot()
    engine._extractor = SimpleNamespace(extract=lambda _, ref: ref)
    first = _tone(220, 0.1, 3.0)
    # brief 只有 1.1 秒的 660 Hz，前面补 1 秒、后面补 0.9 秒静音，凑成 3 秒对齐长度。
    brief = np.pad(_tone(660, 0.1, 1.1), (16000, 14400))

    def active_candidate(audio, origin):
        """按 5% 峰值阈值找出有声区间，把它当 clip 写回候选。"""
        c = _candidate(audio, origin, engine._embedder)
        active = np.flatnonzero(np.abs(audio) > np.max(np.abs(audio)) * 0.05)
        c.clips = ((active[0] / 16000, (active[-1] + 1) / 16000, 1.0),)
        return c

    engine._analyze_candidate = active_candidate
    known = _candidate(first, "test", engine._embedder)
    engine._assign_known_identities([known], snapshot=profiles)
    assert known.speaker_id == "a"
    result = recover_short_gallery_tracks(engine, first + brief, [known], profiles)
    assert result is not None
    tracks, _ = result
    # brief 那段只能以匿名 ambiguous 的身份留下，波形要原样保住。
    (unnamed,) = (c for c in tracks if c.speaker_id is None)
    assert unnamed.identity_ambiguous and unnamed.identity_score is None
    assert np.corrcoef(unnamed.audio, brief)[0, 1] > 0.99


@pytest.mark.parametrize("all_enrolled", [True, False])
def test_gallery_routing_reassembles_permuted_stems_and_protects_unregistered_voice(
    tmp_path, all_enrolled
):
    """gallery 路由要能把打乱槽位的 stem 拼回去，并护住那个没登记的声音。"""
    engine = _engine(tmp_path, all_enrolled=all_enrolled)
    # 三路 220/440/660 Hz 纯音，混音就是三者之和。
    refs = [_tone(f, 0.12, 6.25) for f in (220, 440, 660)]
    mixture = sum(refs)
    # 常规路径的旧结果只有一条 660 Hz 的匿名轨道，残差就是混音减去它。
    old = [_candidate(refs[2], "test", engine._embedder)]
    old_residual = mixture - old[0].audio
    engine._extract_conventional_speech_tracks = lambda _: (
        old,
        old_residual,
        ["ambiguous_speaker_identities:1"],
    )
    tracks, residual, warnings = engine._extract_speech_tracks(mixture)
    # 全登记时三路分别认回 a、b、c；否则 660 Hz 那路保持匿名 None。
    expected = {"a", "b", "c" if all_enrolled else None}
    assert {c.speaker_id for c in tracks} == expected
    for c in tracks:
        ref = refs["abc".index(c.speaker_id or "c")]
        assert np.corrcoef(c.audio, ref)[0, 1] > 0.995
    np.testing.assert_allclose(
        sum(c.audio for c in tracks) + residual, mixture, atol=1e-7
    )
    assert warnings == []
    if not all_enrolled:
        # 没有一致的 speech 证据时，没登记的声源必须留在原来的 track 里，
        # 哪怕另外两个名字都对得上也不行。
        engine._stem_identity_views = lambda _: None
        tracks, residual, warnings = engine._extract_speech_tracks(mixture)
        assert tracks is old and residual is old_residual
        assert warnings == ["ambiguous_speaker_identities:1"]
        assert not _covers_existing(
            old, [_candidate(v, "test", engine._embedder) for v in refs[:2]], 16000
        )


def test_disagreeing_local_identities_and_residual_halves_are_withheld(tmp_path):
    """同一个 stem 前后探测出不同身份、或者残差分成两半像两个人时，都不予确认。"""
    engine = _engine(tmp_path)
    gallery = engine._gallery.search_snapshot()
    # switch 前半段 220 Hz、后半段 440 Hz，开头/中间/结尾三次探测必然冲突。
    switch = np.r_[_tone(220, 0.1, 1.5), _tone(440, 0.1, 1.5)]
    assert _local_owner(engine, gallery, switch) is None
    # 残差切成两块分别投票时，各块指向不同的人，归因也只能放弃。
    assert (
        _attribute_residual(
            engine, gallery, _candidate(switch, "test", engine._embedder), {}
        )
        is None
    )
    # 干净的单一 220 Hz、长度 3 秒，切成几块都指向 a，才会被归给 a。
    clean = _candidate(_tone(220, 0.1, 3.0), "test", engine._embedder)
    assert _attribute_residual(engine, gallery, clean, {}) is clean
    assert clean.speaker_id == "a"


def test_near_tied_registered_voices_cannot_claim_a_mask_or_become_an_outsider(
    tmp_path,
):
    """两个已登记声纹分数咬得太紧时，既不能占这个名字，也不能退成匿名外人。"""
    engine = _engine(tmp_path)
    # 再加一个和 a（[1, 0, 0]）夹角只有约 8° 的 similar，两者对 220 Hz 都一样像。
    engine._gallery.upsert_profile("similar", np.array([0.99, 0.14, 0.0]))
    profiles = engine._gallery.search_snapshot()
    audio = _tone(220, 0.1, 3.0)
    other = _candidate(_tone(660, 0.1, 3.0), "test", engine._embedder)
    # 卡在两个名字的边界上：_local_owner 给不出唯一身份，归因也拒绝。
    assert _local_owner(engine, profiles, audio) is None
    assert (
        _attribute_residual(
            engine, profiles, _candidate(audio, "test", engine._embedder), {"c": other}
        )
        is None
    )


def test_short_residual_only_rejoins_an_independently_confirmed_track(tmp_path):
    """短的残差只有在被另一条独立确认的轨道背书之后，才能并回已有说话人。"""
    engine = _engine(tmp_path)
    profiles = engine._gallery.search_snapshot()
    # short 只有 1.1 秒，不足 2 * min_speech_seconds（1.6 秒），得借同名的 anchor 当第二份证据。
    short = _candidate(_tone(220, 0.1, 1.1), "test", engine._embedder)
    anchor = _candidate(_tone(220, 0.1, 3.0), "test", engine._embedder)
    rival = _candidate(_tone(440, 0.1, 3.0), "test", engine._embedder)
    # 已命名集合里只有 rival、或者 anchor 挂错了名字 b，都不给背书。
    assert _attribute_residual(engine, profiles, short, {"b": rival}) is None
    assert _attribute_residual(engine, profiles, short, {"a": rival}) is None
    # a 的名字下有 220 Hz 的 anchor 坐镇、b 的名字下有 440 Hz 的 rival 时，short 才被归给 a。
    assert (
        _attribute_residual(engine, profiles, short, {"a": anchor, "b": rival}) is short
    )
    assert short.speaker_id == "a"


@pytest.mark.parametrize("with_outsider", [False, True])
def test_recursive_attribution_finds_four_overlapping_voices_and_protects_prior_tracks(
    tmp_path,
    with_outsider,
):
    """递归归因要能找出四个重叠的声部，并且不碰已有的 prior 轨道。"""
    engine = _engine(tmp_path)
    rate = engine.sample_rate
    frequencies = np.array([220, 440, 660, 880])
    names = ("a", "b", "c", "d")
    # 四路纯音 refs 就是四个声部的真值。
    refs = [_tone(f, 0.1, 2.5) for f in frequencies]

    def embed(chunk, sample_rate=16000):
        """只取四个目标频点的幅度谱当 4 维 embedding，和 gallery 的 one-hot 正好对上。"""
        spec = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
        scores = spec[np.round(frequencies * len(chunk) / sample_rate).astype(int)]
        return (scores / max(1e-12, np.linalg.norm(scores))).astype(np.float32)

    # 三路通道最多暴露两个单独声部加一个混合体；
    # 第三路里的那几个声部只能靠再跑一遍残差才拆得出来。
    def separate(chunk):
        """假盲分离器：两个最强频点各占一路，剩下频谱作第三路，增益 -1/2/0.5 各不相同。"""
        spec = np.fft.rfft(chunk)
        bins = np.round(frequencies * len(chunk) / rate).astype(int)
        a, b = bins[np.argsort(np.abs(spec[bins]))[-2:]]
        left, right = np.zeros_like(spec), np.zeros_like(spec)
        left[a], right[b] = spec[a], spec[b]
        return [
            np.fft.irfft(y, n=len(chunk)).astype(np.float32) * gain
            for y, gain in zip((left, right, spec - left - right), (-1, 2, 0.5))
        ]

    model = SimpleNamespace(embed=embed)
    engine._embedder = engine._identity_embedder = model
    engine._gallery = Gallery(
        tmp_path / "four.sqlite", model_id="tones", model_sha256="test", embedding_dim=4
    )
    # d 未登记时，prior 里先塞一条 880 Hz 的轨道，让它后面以未登记声部的方式被保住。
    for name, vector in zip(names, np.eye(4), strict=True):
        if not with_outsider or name != "d":
            engine._gallery.upsert_profile(name, vector)
    engine._blind_separator = SimpleNamespace(separate=separate, num_sources=3)
    engine._embed_track = lambda y, _: embed(y)
    engine._analyze_candidate = lambda y, origin: _candidate(y, origin, model)
    prior = [_candidate(refs[0], "prior", model)]
    if with_outsider:
        # 未登记的声源太响，不能当没建模的 residual 丢在一边；
        # 它之前的轨道里有足够语音，可以做两次探测。
        prior.append(_candidate(refs[3], "prior", model))
        engine._assign_known_identities(prior)
    engine._extract_conventional_speech_tracks = lambda mix: (
        prior,
        mix - sum(c.audio for c in prior),
        [],
    )
    tracks, residual, warnings = engine._extract_speech_tracks(sum(refs))
    assert warnings == []
    expected = {"a", "b", "c", None if with_outsider else "d"}
    assert {c.speaker_id for c in tracks} == expected
    if with_outsider:
        # 未知的第四个声音以 gallery:local_reference 的本地参考身份留下，不会被写进 gallery。
        local = next(c for c in tracks if c.speaker_id is None)
        assert "gallery:local_reference" in local.origins
        assert len(engine._gallery.list_profiles()) == 3
    assert all("sepformer:gallery_recursive" in c.origins for c in tracks)
    for track in tracks:
        assert (
            np.corrcoef(track.audio, refs[names.index(track.speaker_id or "d")])[0, 1]
            > 0.99
        )
    np.testing.assert_allclose(
        sum(c.audio for c in tracks) + residual, sum(refs), atol=1e-7
    )
    # 稀疏场景必须保留之前的结果；已经有完美的四说话人解时，同等人数的替代解也赢不了。
    assert engine._extract_speech_tracks(refs[0] + refs[1])[0] is prior
    prior[:] = [_candidate(ref, "prior", model) for ref in refs]
    assert engine._extract_speech_tracks(sum(refs))[0] is prior


def test_recursive_name_requires_support_from_the_separated_band(tmp_path):
    """递归给名字时，要求分离出来的那个频带本身也能支持这个名字。"""
    from bvr.decomposer.gallery_overlap import _verify_claims

    engine = _engine(tmp_path)
    profiles = engine._gallery.search_snapshot()
    tracks = {
        name: _candidate(_tone(f, 0.1, 3), "test", engine._embedder)
        for name, f in zip("abc", (220, 440, 660))
    }
    outsider = tracks["c"]
    # 输出高频带看起来像 c，真正的分离器输出里却没有唯一赢家；
    # 两条路径都走真实的 gallery 查询来验证。
    extract = engine._track_identity_embedding
    engine._track_identity_embedding = lambda track: (
        np.ones(3)
        if track is not outsider and np.argmax(track.embedding) == 2
        else extract(track)
    )
    assert _verify_claims(engine, profiles, tracks)
    # 匿名的尾巴 c 被判为歧义，a、b 正常拿到名字。
    assert outsider.speaker_id is None and outsider.identity_ambiguous
    assert [tracks[name].speaker_id for name in "ab"] == ["a", "b"]
    # 没有第二个身份视图、或者 identity embedding 直接返回 None，都不给确认。
    engine._stem_identity_views = lambda _: None
    assert not _verify_claims(engine, profiles, tracks)
    engine._track_identity_embedding = lambda _: None
    assert not _verify_claims(engine, profiles, tracks)


def test_local_voice_requires_matching_waveform_and_a_margin_over_the_gallery(tmp_path):
    """本地声音要立案，波形必须对得上，而且要比 gallery 里的名字高出一截 margin。"""
    from bvr.decomposer.gallery_overlap import _confirm_local_track, _local_reference

    engine = _engine(tmp_path, all_enrolled=False)
    named = {
        name: _candidate(_tone(f, 0.1, 2), "test", engine._embedder)
        for name, f in (("a", 220), ("b", 440))
    }
    # old 是未登记的 660 Hz；先给三条轨道分配已知身份，再取本地参考 anchor。
    old = _candidate(_tone(660, 0.1, 2), "test", engine._embedder)
    engine._assign_known_identities([*named.values(), old])
    anchor = _local_reference(engine, [*named.values(), old])
    assert anchor is not None
    gallery = engine._gallery.search_snapshot()
    # 同一个 embedding、相位却无关：已登记的声音不能冒充旧波形的支撑。
    different = np.sin(2 * np.pi * 660 * np.arange(len(old.audio)) / 16000).astype(
        np.float32
    )
    track = _candidate(different, "test", engine._embedder)
    assert not _confirm_local_track(engine, gallery, anchor, track, named)
    # 波形真正一致（old 的拷贝）时才能确认。
    clean = _candidate(old.audio.copy(), "test", engine._embedder)
    assert _confirm_local_track(engine, gallery, anchor, clean, named)
    # 登记一个和 old 几乎同向的 lookalike 后，本地参考不再有 margin，确认失败。
    engine._gallery.upsert_profile("lookalike", np.array([0.0, 0.1, 0.995]))
    assert not _confirm_local_track(
        engine, engine._gallery.search_snapshot(), anchor, clean, named
    )


def test_rate_recursion_removes_only_voices_confirmed_in_both_renders(
    tmp_path, monkeypatch
):
    """rate 递归只移除在两次渲染里都被确认的声部，拿不准的就留成匿名残余。"""
    engine = _engine(tmp_path)
    # 四路 220/440/660/880 Hz 纯音，gallery 正好是 4 维 one-hot。
    refs = np.stack([_tone(f, 0.1, 2.5) for f in (220, 440, 660, 880)])
    gallery = Gallery(
        tmp_path / "recursive.sqlite",
        model_id="four",
        model_sha256="test",
        embedding_dim=4,
    )
    for name, row in zip("abcd", np.eye(4), strict=True):
        gallery.upsert_profile(name, row)
    snap = gallery.search_snapshot()
    engine._track_identity_embedding = lambda c: c.embedding

    def track(audio, origin):
        """用音频和四路 refs 的内积当 4 维 embedding，再包成 `_SpeechCandidate`。"""
        vector = np.abs(refs @ audio)
        return _SpeechCandidate(
            audio, ((0.0, 2.5, 1.0),), vector / np.linalg.norm(vector), 1.0, (origin,)
        )

    def masks(_engine, residual, _band, *, alternate):
        """假 `rate_masks`：按 refs 投影出各声部、只留增益 > 0.05 的，超过 3 路就合并后两路。"""
        gains = (refs @ residual) / np.sum(refs**2, axis=1)
        present = [r * gain for r, gain in zip(refs, gains, strict=True) if gain > 0.05]
        if len(present) > 3:
            # 分离器只有 3 路输出，第 3、4 路并成一条混合通道。
            present = [*present[:2], present[2] + present[3]]
        return [
            track(wave, "test") for wave in (present[::-1] if alternate else present)
        ]

    band = np.empty(0)
    mix = refs.sum(axis=0)
    initial = masks(engine, mix, band, alternate=False)
    monkeypatch.setattr("bvr.decomposer.gallery_rate.rate_masks", masks)
    monkeypatch.setattr(
        "bvr.decomposer.gallery_rate._analyze_local_track",
        lambda _, y, origin: track(y, origin),
    )
    result = recover_rate_crowd(engine, snap, mix, initial, [], band, 4)
    assert result is not None
    tracks, residual = result
    # 四路都认回 a/b/c/d，波形和 refs 几乎完全相关，加上 residual 精确还原 mix。
    assert {c.speaker_id for c in tracks} == set("abcd")
    for c in tracks:
        assert np.corrcoef(c.audio, refs["abcd".index(c.speaker_id)])[0, 1] > 0.999
    np.testing.assert_allclose(sum(c.audio for c in tracks) + residual, mix, atol=1e-7)
    # 已有保护轨道的名字不在库里（previous）、或者把名字挪到另一条波形上时，整个结果都拒绝。
    protected = replace(tracks[0], speaker_id="previous")
    assert recover_rate_crowd(engine, snap, mix, initial, [protected], band, 4) is None
    swapped = replace(tracks[0], speaker_id=tracks[1].speaker_id)
    assert recover_rate_crowd(engine, snap, mix, initial, [swapped], band, 4) is None
    # 用不含 d 的 profiles 另造一个快照，并让两个身份视图始终一致。
    held = type(snap)(4, tuple((r, v) for r, v in snap.profiles if r["id"] != "d"))
    engine._stem_identity_views = lambda c: np.stack([c.embedding, c.embedding])
    # c+d 的混合 mask 在 d 缺席时也能声称是 c；这条混合通道被退休后，
    # 剩下的独立确认声部太少，尾部残余不能接受。
    assert recover_rate_crowd(engine, held, mix, initial, [], band, 4) is None
    # 往混音里再叠一份 a 之后，递归终于能接受结果，未登记的 d 以匿名残余留下。
    open_mix = mix + refs[0]
    open_masks = masks(engine, open_mix, band, alternate=False)
    result = recover_rate_crowd(engine, held, open_mix, open_masks, [], band, 4)
    assert result is not None
    tracks, residual = result
    anonymous = next(c for c in tracks if c.speaker_id is None)
    assert {c.speaker_id for c in tracks} == {"a", "b", "c", None}
    assert "gallery:anonymous_remainder" in anonymous.origins
    assert np.corrcoef(anonymous.audio, refs[3])[0, 1] > 0.999
    np.testing.assert_allclose(
        sum(c.audio for c in tracks) + residual, open_mix, atol=1e-7
    )
    # 第二个身份视图指向 a、而不是匿名残余自己时，匿名残余得不到确认。
    engine._stem_identity_views = lambda c: np.stack([c.embedding, np.eye(4)[0]])
    assert recover_rate_crowd(engine, held, open_mix, open_masks, [], band, 4) is None
    # 分离器只吐出一条整段混音的假轨道时，同样拒绝。
    monkeypatch.setattr(
        "bvr.decomposer.gallery_rate.rate_masks", lambda *a, **k: [track(mix, "failed")]
    )
    assert recover_rate_crowd(engine, snap, mix, initial, [], band, 4) is None
