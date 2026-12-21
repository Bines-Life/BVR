"""Find background waveform supported by separators tracking both known fragments."""

import numpy as np

from .soundtrack_faint import _matched_lane, _shared_residual
from .sung_evidence import correlation, scores


def local_views(engine, mix, background, track, anchors, a, b):
    r = engine.sample_rate
    views = []
    for context in (1.0, 0.75):
        pad = (b - a) * context
        lo = max(0, round((a - pad) * r))
        hi = min(len(mix), round((b + pad) * r))
        block, old = mix[lo:hi], track.audio[lo:hi]
        refs = [slice(round(s * r) - lo, round(h * r) - lo) for s, h in anchors]
        region = slice(round(a * r) - lo, round(b * r) - lo)
        lanes = []
        for model in (engine._pair_separator, engine._wideband):
            lane = _matched_lane(model.separate(block), old, refs)
            if lane is None:
                return []
            p = scores(engine, lane[region])
            if p["speech"] <= 0.80 or p["singing"] >= 0.25 or p["music"] >= 0.45:
                return []
            lanes.append(lane)
        part = _shared_residual(*lanes, old, background[lo:hi])
        views.append((lo, hi, lanes, part))
    return views


def agreed_part(views, lo, hi, background):
    estimates = []
    for start, _, (pair, triple), residual in views:
        sl = slice(lo - start, hi - start)
        if correlation(pair[sl], triple[sl]) < 0.67:
            return None
        estimates.append(residual[sl])
    if correlation(*estimates) < 0.87 or min(
        np.linalg.norm(z) for z in estimates
    ) < 0.12 * np.linalg.norm(background):
        return None
    if min(correlation(z, background) for z in estimates) < 0.23:
        return None
    return estimates[0]
