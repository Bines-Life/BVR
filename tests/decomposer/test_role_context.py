"""一段较长的说话片段不能把中途切去唱歌或音乐的事实藏起来喵。"""

from types import SimpleNamespace

import numpy as np

from bvr.decomposer import role_context


def test_singing_in_the_ending_vetoes_a_positive_whole_clip_tag(monkeypatch):
    """结尾混进唱歌时，整段 clip 的正面 speech 标签必须被否决。"""
    engine = SimpleNamespace(sample_rate=100)
    # 前半段是普通语音，后半段整段判成 singing，拼成一段 300 帧的长片段
    words = np.concatenate((-np.ones(150), np.ones(150)))

    def judge(_, clip):
        """按片段是否全为正数来伪装成分器打分，模拟后半段在唱歌。"""
        singing = bool(np.all(clip > 0))
        return {
            "speech": 0.42 if singing else 0.95,
            "singing": 0.81 if singing else 0.01,
            "music": 0.1,
            "animal": 0.0,
            "environment": 0.0,
        }

    monkeypatch.setattr(role_context, "scores", judge)
    assert not role_context.contextual_speech(engine, words)
    assert role_context.contextual_speech(engine, -np.ones(300))


def test_music_at_one_end_cannot_borrow_the_opposite_speech_context(monkeypatch):
    """一端是音乐时，不能借用另一端语音的上下文来洗白。"""
    engine = SimpleNamespace(sample_rate=100)
    words = np.concatenate((-np.ones(150), np.ones(150)))

    def judge(_, clip):
        """只有正半段才把 music 拉高，考验上下文切分是否按段独立判断。"""
        return {
            "speech": 0.92,
            "singing": 0.02,
            "music": 0.90 if clip.mean() > 0.2 else 0.01,
            "animal": 0.0,
            "environment": 0.0,
        }

    monkeypatch.setattr(role_context, "scores", judge)
    assert not role_context.contextual_speech(engine, words)


def test_single_voice_cannot_start_a_context_retry(monkeypatch):
    """只有单一音色时，不能借上下文重试把素材丢去分离器。"""
    from bvr.decomposer import contextual_dialogue as retry

    # labels 形状是 帧×通道×3，这里只激活第 1 个通道，代表只有一个说话人
    labels = np.zeros((1, 100, 3), dtype=bool)
    labels[0, :, 1] = True
    diarizer = SimpleNamespace(local_activity=lambda *_: (labels, None, 0.03))
    engine = SimpleNamespace(sample_rate=100, _diarizer=diarizer, _semantic=object())
    monkeypatch.setattr(retry, "scores", lambda *_: {"speech": 0.99, "singing": 0.0})

    def unexpected(*args):
        """被调用就说明不该走分离器，直接让测试炸掉。"""
        raise AssertionError("single voice unnecessarily sent to the separator")

    monkeypatch.setattr(retry, "separation_views", unexpected)
    assert retry.contextual_dialogue(engine, np.ones(300), [], None) is None
