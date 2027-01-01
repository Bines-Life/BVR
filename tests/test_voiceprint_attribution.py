"""声纹归属相关的回归测试，覆盖歧义/未知判定、分区证据、阈值优先级与校准的联动。

用双音调信号配假 embedder 和假分段器拼出一个可控的 `VoiceprintEngine`，验证归属决策在各种边界下都老实听话喵。
"""

import threading
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from bvr import EngineConfig, RecognitionStatus, VerificationStatus, VoiceprintEngine
from bvr.audio import load_audio
from bvr.errors import AudioLoadError, EnrollmentError
from bvr.gallery import Gallery
from bvr.types import SemanticAssessment
from bvr.vad import SpeechSegment


def tone(first, second, seconds=1):
    """按 16kHz 生成指定秒数的 220Hz/440Hz 双音调测试信号，`first`/`second` 是两路幅度系数。"""
    # 时间轴按 16kHz 步进，采样点数四舍五入，免得浮点误差少算一个点哟。
    t = np.arange(round(seconds * 16000)) / 16000
    return (
        0.1
        * (first * np.cos(2 * np.pi * 220 * t) + second * np.cos(2 * np.pi * 440 * t))
    ).astype("float32")


class ToneEmbedder:
    """把双音调信号投影成 220Hz/440Hz 两个频点能量比的假 embedder，输出 2 维向量。"""

    model_id = "two-tone"

    def embed(self, samples, sample_rate):
        """取两个频点的谱幅度并做 L2 归一化，返回落在单位圆上的 embedding。"""
        spectrum = np.abs(np.fft.rfft(samples))
        # 按频率换算成 rfft 的 bin 下标，只留 220Hz 和 440Hz 两个分量。
        bands = spectrum[[round(f * len(samples) / sample_rate) for f in (220, 440)]]
        return (bands / np.linalg.norm(bands)).astype("float32")


class ToneSegmenter:
    """按 100ms 分块做能量门限分段的假 VAD，块内最大绝对值超过 0.01 就当有人在说话。"""

    def segments(self, samples, sample_rate):
        """扫描活动块边界并返回 `SpeechSegment` 列表，整段无声时返回空列表。"""
        block = sample_rate // 10
        # 每 100ms 判一次有没有信号，够用就行，才不是在偷懒呢。
        active = [
            np.max(np.abs(samples[i : i + block])) > 0.01
            for i in range(0, len(samples), block)
        ]
        # 首尾各垫一个 False，差分后正负跳变两两配对就是每段语音的起止点喵。
        edges = np.flatnonzero(np.diff([False, *active, False])) * block
        return [
            SpeechSegment(start, min(end, len(samples)))
            for start, end in edges.reshape(-1, 2)
        ]


@pytest.fixture
def engine(tmp_path):
    """绕过 `__init__` 手工装配一个用假分段器和假 embedder 的引擎，并预注册 alice/bob 两个档案。"""
    eng = object.__new__(VoiceprintEngine)
    eng.config = EngineConfig()
    eng._segmenter = ToneSegmenter()
    eng._embedder = ToneEmbedder()
    # 语义评估和降噪都置空，这段测试只想看纯几何打分那条路径。
    eng._semantic = eng._denoiser = None
    eng._gallery_lock = threading.RLock()
    eng._gallery = Gallery(
        tmp_path / "voices.sqlite",
        model_id="two-tone",
        model_sha256="test",
        embedding_dim=2,
    )
    # alice 只留 220Hz、bob 只留 440Hz，两者在 embedding 空间里正好正交。
    eng.enroll("alice", (tone(1, 0, 4), 16000))
    eng.enroll("bob", (tone(0, 1, 4), 16000))
    return eng


def two_turns(first, second):
    """用 1 秒静音块把两段音频拼起来，模拟中间带停顿的两段语音录音。"""
    # 中间塞 16000 个 0，16kHz 下正好 1 秒，分段器才能切出两个独立区间。
    return (np.concatenate([first, np.zeros(16000, dtype="float32"), second]), 16000)


@pytest.mark.parametrize(
    "integer", [np.int16, np.int32, np.int64, np.uint16, np.uint64]
)
def test_single_pcm_enrollment_uses_same_rate_contract_as_analysis(engine, integer):
    class Recording(tuple):
        pass

    wave = tone(1, 0, 4) * 32768
    pcm = np.stack([wave, -wave], axis=1).astype(">i2")[::-1]
    pcm.setflags(write=False)
    source = Recording((pcm, integer(16000)))
    report = engine.analyze(source)
    expected = engine.enroll("pcm", [(pcm, 16000)])
    vector = engine.gallery.get_profile("pcm")["embedding"]
    actual = engine.enroll("pcm", source, replace=True)
    assert actual == replace(expected, replaced=True)
    assert actual.sample_count == 1 and actual.accepted_seconds == report.speech_seconds
    np.testing.assert_array_equal(
        engine.gallery.get_profile("pcm")["embedding"], vector
    )


def test_enrollment_keeps_pairs_of_recordings_separate(engine, tmp_path):
    pcm = (tone(1, 0, 4), np.int32(16000))
    path = tmp_path / "sample.wav"
    sf.write(path, *pcm)
    for pair in ((pcm, pcm), (path, path.read_bytes()), (load_audio(path), pcm)):
        result = engine.enroll("alice", pair, replace=True)
        assert result.sample_count == 2 and result.accepted_seconds == 8.0
    quiet = (np.zeros(64000, dtype=np.int16), np.uint64(16000))
    with pytest.raises(EnrollmentError):
        engine.enroll("alice", quiet, replace=True)
    assert engine.enroll("alice", (quiet, pcm), replace=True).sample_count == 1
    for invalid in ((pcm[0], pcm[0]), [pcm[0], 16000], (pcm, object())):
        with pytest.raises(AudioLoadError):
            engine.enroll("alice", invalid, replace=True)


@pytest.mark.parametrize(
    "rate",
    [
        True,
        np.bool_(True),
        16000.0,
        np.float32(16000),
        "16000",
        np.array(16000),
        np.array([16000]),
        np.timedelta64(16000, "s"),
        np.int32(999),
        np.uint64(2**64 - 1),
        768001,
        None,
    ],
)
def test_invalid_pcm_rate_cannot_replace_an_existing_profile(engine, rate):
    previous = engine.gallery.get_profile("alice")["embedding"]
    source = (tone(0, 1, 4), rate)
    with pytest.raises(AudioLoadError) as error:
        engine.analyze(source)
    for inputs in (source, [(source[0], 16000), source]):
        with pytest.raises(AudioLoadError) as rejected:
            engine.enroll("alice", inputs, replace=True)
        assert str(rejected.value) == str(error.value)
    np.testing.assert_array_equal(
        engine.gallery.get_profile("alice")["embedding"], previous
    )


def test_clean_impostor_retains_raw_scores_and_respects_calibration(engine):
    """验证干净冒认者保留原始分数但受校准约束：库内对比度不足判 AMBIGUOUS，显式阈值或单人阈值可以放行。"""
    # 把 bob 改成 alice 的反方向，再塞一个夹角很小的第三人，人为压低库内对比度。
    engine.gallery.upsert_profile("bob", np.array([-1, 0]), replace=True)
    angle = np.deg2rad(-15)
    engine.gallery.upsert_profile("third", np.array([np.cos(angle), np.sin(angle)]))
    # query 与 alice 的分数为 cos(55°)，比默认阈值高，但校准拦截仍应生效。
    angle = np.deg2rad(55)
    speech = tone(np.cos(angle), np.sin(angle), 4)
    query = (np.pad(speech, 8000), 16000)
    result = engine.identify(query, top_k=1)
    assert result.status is RecognitionStatus.AMBIGUOUS
    assert result.reason == "insufficient_gallery_contrast"
    assert result.score == pytest.approx(np.cos(angle))
    assert result.candidates[0].speaker_id == "alice" and result.speaker_id is None
    assert [r.speaker_id for r in result.region_matches] == [None]
    assert engine.identify(query, threshold=0.525).speaker_id == "alice"
    assert engine.verify("alice", query).verified
    # 全程都有语音的录音没有独立背景可估计，所以不该被校准拦下喵。
    assert engine.identify((speech, 16000)).speaker_id == "alice"
    engine.gallery.set_threshold("alice", 0.525)
    assert engine.identify(query).speaker_id == "alice"


def test_close_region_winners_do_not_invent_multiple_speakers(engine):
    """验证两个区间各自胜出的 margin 都不够时保持 AMBIGUOUS，不会凭空判成多说话人。"""
    # 两段音频都混了 220Hz 和 440Hz，只是主次互换，谁也别想拉开差距。
    query = two_turns(tone(1, 0.99), tone(0.99, 1))
    result = engine.identify(query, top_k=1)
    assert result.status is RecognitionStatus.AMBIGUOUS
    assert [r.speaker_id for r in result.region_matches] == [None, None]
    assert len(result.candidates) == 1
    assert result.candidates[0].margin < engine.config.match_margin


def test_full_recording_requires_one_supporting_registration(engine):
    """验证整段被判为单人语音时，至少要有一条注册样本明确支持该说话人，否则降级为 UNKNOWN。"""

    class Speech:
        """永远判定为语音的语义评估替身。"""

        def assess(self, samples, sample_rate):
            """返回语音概率恒为 1.0 的评估结果。"""
            return SemanticAssessment(speech_probability=1.0)

    engine._semantic = Speech()
    # 两条注册样本主方向一致，第二条只带一点点 440Hz 偏差。
    engine.enroll(
        "alice", [(tone(1, 0, 4), 16000), (tone(1, 0.04, 4), 16000)], replace=True
    )
    # bob 和第三人都放在 alice 附近，让整段录音的候选只剩一条有把握的。
    engine.gallery.upsert_profile("bob", np.array([0.5, -0.866]), replace=True)
    engine.gallery.upsert_profile("third", np.array([0.42, -0.91]))
    # 单位向量，与 alice 的余弦相似度正好是 0.65，卡在阈值附近。
    signal = tone(0.65, np.sqrt(1 - 0.65**2), 4)
    assert engine.identify((signal, 16000)).speaker_id == "alice"
    # 周期性压低音量，让部分注册样本对 query 的支持度掉下去。
    envelope = np.where(np.arange(len(signal)) % 1600 < 640, 0.05, 1.0)
    query = ((signal * envelope).astype(np.float32), 16000)
    result = engine.identify(query)
    assert result.status is RecognitionStatus.UNKNOWN
    assert result.reason == "insufficient_enrollment_support"
    assert result.candidates[0].speaker_id == "alice"
    assert result.score > result.threshold
    assert engine.identify((tone(1, 0.04, 4), 16000)).speaker_id == "alice"
    assert engine.identify(query, threshold=result.threshold).speaker_id == "alice"
    engine.gallery.set_threshold("alice", result.threshold)
    assert engine.identify(query).speaker_id == "alice"

    # 两次注册用同一条录音，只算一条有效支持，拦截应当解除喵。
    same_recording = (tone(1, 0, 4), 16000)
    engine.enroll("alice", [same_recording, same_recording], replace=True)
    assert engine.identify(query).speaker_id == "alice"


def test_inconsistent_recording_retains_confident_region_evidence(engine):
    """验证录音前后段分别确定地匹配 alice/bob 时判 MULTIPLE_SPEAKERS，verify 报 LOW_QUALITY；删掉 bob 后退化为 AMBIGUOUS。"""
    # 前一段纯 220Hz 归 alice，后一段纯 440Hz 归 bob，中间隔 1 秒静音。
    query = two_turns(tone(1, 0), tone(0, 1))
    result = engine.identify(query)
    assert result.status is RecognitionStatus.MULTIPLE_SPEAKERS
    assert [r.speaker_id for r in result.region_matches] == ["alice", "bob"]
    assert result.speaker_id is None and result.score is None
    check = engine.verify("alice", query)
    assert check.status is VerificationStatus.LOW_QUALITY and not check.verified
    engine.gallery.delete_profile("bob")
    assert engine.identify(query).status is RecognitionStatus.AMBIGUOUS


def test_threshold_precedence_applies_to_whole_recording_and_regions(engine):
    """验证 threshold 优先级为调用参数高于档案阈值、档案阈值高于全局默认，且同时作用于整段和分区决策。"""
    # 两段都混合了 220Hz/440Hz，分界线交给阈值来卡。
    query = two_turns(tone(1, 0.5), tone(0.5, 1))
    # 先把两个档案阈值抬到 0.95，整段录音就该判成未知。
    for person in ("alice", "bob"):
        engine.gallery.set_threshold(person, 0.95)
    assert engine.identify(query).status is RecognitionStatus.UNKNOWN
    # 调用参数 0.85 覆盖档案阈值，两个区间重新各自认出 alice 和 bob。
    result = engine.identify(query, threshold=0.85)
    assert result.status is RecognitionStatus.MULTIPLE_SPEAKERS
    assert [r.speaker_id for r in result.region_matches] == ["alice", "bob"]
    # 反过来把档案阈值降到 0.7、调用参数提到 0.95，还是参数说了算。
    for person in ("alice", "bob"):
        engine.gallery.set_threshold(person, 0.7)
    result = engine.identify(query, threshold=0.95)
    assert result.status is RecognitionStatus.UNKNOWN
    assert [r.speaker_id for r in result.region_matches] == [None, None]


def test_contiguous_voices_use_disjoint_window_evidence(engine):
    """验证同一 region 内紧挨着的两个说话人靠不重叠的窗口证据拆开判定，样本太短导致窗口重叠时不拆。"""
    # 4 秒 alice 加 2 秒 bob 首尾相接，中间没有静音，分段器只会给出一个 region。
    source = (np.concatenate([tone(1, 0, 4), tone(0, 1, 2)]), 16000)
    result = engine.identify(source)
    assert len(result.analysis.regions) == 1
    assert result.status is RecognitionStatus.MULTIPLE_SPEAKERS
    assert result.reason == "different_profiles_matched_within_region"
    assert result.speaker_id is None
    assert [
        (r.index, r.start_seconds, r.end_seconds, r.speaker_id)
        for r in result.region_matches
    ] == [
        (0, 0.0, 2.0, "alice"),
        (0, 4.0, 6.0, "bob"),
    ]
    verification = engine.verify("alice", source)
    assert not verification.verified and verification.reason == "multiple_speakers"
    # 这条更短的样本首尾 2 秒窗口会重叠 1 秒，共享证据就不能当独立窗口用啦。
    short = engine.identify((np.concatenate([tone(1, 0, 1.5), tone(0, 1, 1.5)]), 16000))
    assert short.status is not RecognitionStatus.MULTIPLE_SPEAKERS
    assert len(short.region_matches) == 1


def test_long_sample_cannot_hide_another_speaker_on_replace(engine):
    """验证 replace 注册混入另一说话人的长样本会抛 EnrollmentError，且原有档案不被覆盖。"""
    original = engine.gallery.get_profile("alice")["embedding"]
    # 10 秒长样本指望靠时长把 1 秒的异类样本稀释掉，可惜一致性校验不买账。
    with pytest.raises(EnrollmentError, match="一致性"):
        engine.enroll(
            "alice", [(tone(0, 1, 10), 16000), (tone(1, 0), 16000)], replace=True
        )
    # 注册失败必须回滚，alice 的 embedding 一点都不能变。
    np.testing.assert_array_equal(
        engine.gallery.get_profile("alice")["embedding"], original
    )


def test_gallery_cutoff_reaches_verify_identify_and_regional_decisions(engine):
    """验证校准出的 gallery cutoff 同步作用于 verify、identify 和分区匹配，手动设阈值仍可覆盖。"""
    # 第三个档案离 alice 很近，会把 cohort cutoff 抬到很高。
    engine.gallery.upsert_profile("similar", np.array([0.96, -0.28]))
    # query 与 alice 的余弦相似度是 0.9，校准前能轻松通过默认阈值。
    query = (tone(0.9, np.sqrt(1 - 0.9**2), 4), 16000)
    assert engine.verify("alice", query).verified
    assert engine.identify(query).speaker_id == "alice"
    report = engine.gallery.calibrate_threshold(minimum=0.525, target_far=0, apply=True)
    check = engine.verify("alice", query)
    assert not check.verified and check.threshold == report["threshold"]
    identified = engine.identify(query)
    assert identified.status is RecognitionStatus.UNKNOWN
    assert all(row.speaker_id is None for row in identified.region_matches)
    assert engine.verify("alice", query, threshold=0.8).verified
    engine.gallery.set_threshold("alice", 0.8)
    assert engine.identify(query).speaker_id == "alice"


def test_cross_recording_threshold_is_independent_of_identification_cutoff(engine):
    """验证注册录音之间的相似度下限独立于整段匹配阈值，把 match_threshold 压到 0.1 也影响不到注册校验。"""
    # 两条注册录音余弦相似度约 0.4，不够像，默认下限会直接拒绝。
    sources = [(tone(1, 0, 4), 16000), (tone(0.4, 0.9165, 4), 16000)]
    engine.config = replace(engine.config, match_threshold=0.1)
    with pytest.raises(EnrollmentError, match="注册录音之间"):
        engine.enroll("new", sources)
    # 把录音间下限放到 0.35 低于 0.4，两条样本才被放行喵。
    engine.config = replace(engine.config, min_enrollment_sample_similarity=0.35)
    assert engine.enroll("new", sources).sample_count == 2


@pytest.mark.parametrize("legacy, expected", [(False, "alice"), (True, "bob")])
def test_full_context_uses_selected_enhancement(engine, legacy, expected):
    """验证 legacy_raw_context 开关决定整段上下文取降噪后还是降噪前的音频，且降噪路径确实生效。"""

    class Denoiser:
        """把任意输入替换成 alice 音调的降噪替身，还故意截短 32 个采样点。"""

        def denoise(self, samples, sample_rate):
            """返回同长度的 220Hz 单音调信号，末尾少 32 个采样点。"""
            return tone(1, 0, len(samples) / sample_rate)[:-32]

    # 强制走降噪路径，再用 legacy 开关切换上下文取降噪前还是降噪后的 embedding。
    engine.config = replace(
        engine.config, denoise_mode="always", legacy_raw_context=legacy
    )
    engine._denoiser = Denoiser()
    # 原始录音是 bob 的 440Hz，降噪器会把它改成 alice 的 220Hz，正好区分两种上下文。
    result = engine.identify((tone(0, 1, 4), 16000))
    assert result.analysis.regions[0].denoised
    assert result.speaker_id == expected


@pytest.mark.parametrize("threshold", [float("nan"), -0.1, 1.1])
def test_invalid_query_threshold_is_rejected(engine, threshold):
    """验证 NaN 和越界阈值在 identify/verify 的显式 threshold 参数上都会被拒绝。"""
    with pytest.raises(ValueError, match="threshold"):
        engine.identify((tone(1, 0), 16000), threshold=threshold)
    with pytest.raises(ValueError, match="threshold"):
        engine.verify("alice", (tone(1, 0), 16000), threshold=threshold)


@pytest.mark.parametrize("raw_speech, expected_raw_vote", [(0.2, False), (0.9, True)])
def test_raw_context_can_only_contribute_after_independent_gate(
    engine, raw_speech, expected_raw_vote
):
    """验证原始音频上下文只有在独立语义门控也判为语音时才计入 embedding，否则那一票作废。"""
    # 用 SimpleNamespace 现搓替身，省得为单个用例专门建类，哼。
    from types import SimpleNamespace

    # 第一次 assess 给原始音频，第二次给降噪后的音频，按调用顺序消耗。
    assessments = iter(
        [
            SemanticAssessment(speech_probability=raw_speech),
            SemanticAssessment(speech_probability=0.9),
        ]
    )
    engine.config = replace(engine.config, denoise_mode="always")
    engine._semantic = SimpleNamespace(assess=lambda *_: next(assessments))
    engine._denoiser = SimpleNamespace(denoise=lambda *_: tone(1, 1, 4))
    internal = engine._analyze_internal((tone(0, 1, 4), 16000))
    # 降噪后的音频是两个频点等幅，embedding 就是 [1,1] 归一化。
    expected = np.array([1.0, 1.0]) / np.sqrt(2)
    if expected_raw_vote:
        # 原始音频那一票通过门控时，再叠加 440Hz 方向的向量并重新归一化。
        expected += [0.0, 1.0]
        expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(internal.embedding, expected, atol=1e-5)
