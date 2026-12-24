"""验证 cluster 编号只在各自的 diarization run 内部有效，跨视图撞号不算同一个人喵。

`_events` 和 `_returns` 都必须各自独立地把 burst 关联到前面同一个说话 cue，
才允许把两个视图里数字恰好相同的来源当成同一个朗读者。
"""

from types import SimpleNamespace

from bvr.decomposer.soundtrack_returned_copy import _events
from bvr.decomposer.soundtrack_words import _returns
from bvr.diarization_types import DiarizationSegment as Segment


def test_matching_numbers_from_different_views_do_not_identify_a_reader():
    """两个 diarization 视图里编号刚好相同，也不足以判定是同一位朗读者。"""
    cue = SimpleNamespace(lo=0, hi=48000, owner=0)
    song = Segment(5, 8, 2)
    word = Segment(6.0, 6.6, 9)
    # dry 视图把 0~3 秒标成 9 号、把 6~6.6 秒的 word 也标成 9 号；wet 里 2 号标签含义完全不同。
    dry = [Segment(0, 3, 9), song, word]
    wet = [Segment(0, 3, 2), word, song]
    assert not list(_events(dry, wet, [cue], 5, 8, 16000))
    assert not list(_returns([dry[:1], wet], [cue], 5, 8, 16000))
    # 两个视图各自独立把 burst 关联到前面那个说话 cue 时，互相换编号是没问题的哟。
    wet = [Segment(0, 3, 7), Segment(6.05, 6.56, 7)]
    assert list(_events(dry, wet, [cue], 5, 8, 16000)) == [(6.0, 6.6)]
