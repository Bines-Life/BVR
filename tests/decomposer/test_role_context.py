"""A longer stretch of speech must not conceal a switch to singing or music."""

from types import SimpleNamespace

import numpy as np

from bvr.decomposer import role_context


def test_singing_in_the_ending_vetoes_a_positive_whole_clip_tag(monkeypatch):
    engine = SimpleNamespace(sample_rate=100)
    words = np.concatenate((-np.ones(150), np.ones(150)))

    def judge(_, clip):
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
    engine = SimpleNamespace(sample_rate=100)
    words = np.concatenate((-np.ones(150), np.ones(150)))

    def judge(_, clip):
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
    from bvr.decomposer import contextual_dialogue as retry

    labels = np.zeros((1, 100, 3), dtype=bool)
    labels[0, :, 1] = True
    diarizer = SimpleNamespace(local_activity=lambda *_: (labels, None, 0.03))
    engine = SimpleNamespace(sample_rate=100, _diarizer=diarizer, _semantic=object())
    monkeypatch.setattr(retry, "scores", lambda *_: {"speech": 0.99, "singing": 0.0})

    def unexpected(*args):
        raise AssertionError("single voice unnecessarily sent to the separator")

    monkeypatch.setattr(retry, "separation_views", unexpected)
    assert retry.contextual_dialogue(engine, np.ones(300), [], None) is None
