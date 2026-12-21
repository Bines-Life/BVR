"""Keep one corroborated speaker unchanged while separating a mixed second track."""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..audio import normalize_level
from ..errors import BvrError
from .context import _DecomposerContext
from .recursive_four import _narrow, affinity
from .sung_evidence import consistent_role
from .turn_export import eligible, render_turns, verified_export
from .turn_observation import follow_cues, observed_turns, solo_masks
from .types import _SpeechCandidate


def _guide_activity(engine, mix, old):
    """Three recurring slots in the mix, two on one guide, only one on the other."""
    rate = engine.sample_rate
    signals = [normalize_level(x) for x in (mix, *(c.audio for c in old))]
    chosen = None
    votes = []
    for offset in (0, round(0.8 * rate), round(1.5 * rate)):
        reading = engine._diarizer.local_activity(signals, offset)
        if reading is None:
            return None
        labels, centers, hop = reading
        times = np.sort(labels.sum(1) * hop, axis=1)
        if times.shape[1] < 3 or times[0, -3] < 0.6:
            return None
        singles = np.flatnonzero((times[1:, -1] >= 1.2) & (times[1:, -2] <= 0.10))
        if len(singles) != 1:
            return None
        index = int(singles[0])
        mixed = 1 - index
        other = labels[1 + mixed]
        if (chosen is not None and index != chosen) or (
            other.sum(1) >= 2
        ).sum() * hop < 0.32:
            return None
        chosen = index
        votes.append(
            np.interp(
                np.arange(len(mix)), centers, labels[1 + index].sum(1), left=0, right=0
            )
            > 0.5
        )
    return chosen, np.mean(votes, axis=0)


def _images(engine, mix, kept, remaining, support):
    rate = engine.sample_rate
    sos = butter(5, 3300, fs=rate, output="sos")

    def low(x):
        return sosfiltfilt(sos, x).astype("float32")

    full = _narrow(engine._blind_separator, mix)
    if full is None:
        return None
    c = affinity(low(kept[None]), low(full))[0]
    j = int(c.argmax())
    if c[j] < 0.955 or np.max(abs(np.delete(c, j))) > 0.16:
        return None
    anchors = solo_masks(support)
    first = follow_cues(remaining, np.delete(full, j, axis=0), anchors, rate)
    if first is None:
        return None
    rows = [first]
    for separate in (
        engine._pair_separator.separate,
        lambda x: _narrow(engine._blind_separator, x),
        engine._wideband.separate,
    ):
        raw = separate(remaining)
        part = follow_cues(remaining, raw, anchors, rate) if raw is not None else None
        if part is None:
            return None
        rows.append(part)
    # Independently identified sources must agree on the simultaneous words,
    # not just when a single voice occupies an entire channel.
    both = (support > 0.5).all(0)
    if both.sum() < 0.32 * rate:
        return None
    narrow = low(rows[0])[:, both]
    for witness in rows[1:]:
        c = affinity(narrow, low(witness)[:, both])
        own = np.diag(c)
        if min(own) < 0.70 or min(own - abs(c[[0, 1], [1, 0]])) < 0.28:
            return None
    return np.median(rows, axis=0)


def split_mixed_turn(
    engine: _DecomposerContext, mix: np.ndarray, old: list[_SpeechCandidate]
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    if (
        len(old) != 2
        or engine.config.max_speakers < 3
        or not eligible(engine, mix, old)
    ):
        return None
    try:
        decision = _guide_activity(engine, mix, old)
        if decision is None or not consistent_role(engine, mix, "speech"):
            return None
        k, kept_activity = decision
        keep = old[k]
        remaining = mix - keep.audio
        support = observed_turns(engine, remaining, 2)
        if support is None or len(support) != 2:
            return None
        images = _images(engine, mix, keep.audio, remaining, support)
        if images is None:
            return None
        parts = render_turns(engine, images)
        if parts is None:
            return None
        return verified_export(
            engine, mix, old, [keep, *parts], np.vstack([kept_activity, support])
        )
    except (BvrError, OSError, ValueError, RuntimeError, np.linalg.LinAlgError):
        return None
