"""Cluster numbers are local to their own diarization run."""

from types import SimpleNamespace

from bvr.decomposer.soundtrack_returned_copy import _events
from bvr.decomposer.soundtrack_words import _returns
from bvr.diarization_types import DiarizationSegment as Segment


def test_matching_numbers_from_different_views_do_not_identify_a_reader():
    cue = SimpleNamespace(lo=0, hi=48000, owner=0)
    song = Segment(5, 8, 2)
    word = Segment(6.0, 6.6, 9)
    dry = [Segment(0, 3, 9), song, word]
    wet = [Segment(0, 3, 2), word, song]
    assert not list(_events(dry, wet, [cue], 5, 8, 16000))
    assert not list(_returns([dry[:1], wet], [cue], 5, 8, 16000))
    # Swapping numbers between views is fine when each view independently
    # links the burst to the earlier spoken cue.
    wet = [Segment(0, 3, 7), Segment(6.05, 6.56, 7)]
    assert list(_events(dry, wet, [cue], 5, 8, 16000)) == [(6.0, 6.6)]
