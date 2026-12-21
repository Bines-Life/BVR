"""Score an injected source at the exact samples considered for transfer."""

import numpy as np
from turn_completion_challenges import arrangements

from bvr.decomposer.cinematic_singer import _estimates
from bvr.models.manifest import CINEMATIC_MODEL
from bvr.separation.cinematic import CinematicSeparator


def insert(wave, guide, first, last, scale, rate):
    sl = slice(int(len(guide) * first), int(len(guide) * last))
    n = sl.stop - sl.start
    clip = max(
        (wave[k : k + n] for k in range(0, len(wave) - n + 1, rate // 20)),
        key=np.linalg.norm,
    )
    src = np.zeros_like(guide)
    src[sl] = clip * (
        scale * np.linalg.norm(guide[sl]) / max(1e-10, np.linalg.norm(clip))
    )
    edge = min(round(0.008 * rate), n // 2)
    if edge:
        ramp = np.linspace(0, 1, edge)
        src[sl][:edge] *= ramp
        src[sl][-edge:] *= ramp[::-1]
    return sl, src


class CopyChallenges:
    def __init__(self, sources, models, probe):
        self.cases = list(arrangements(sources))
        self.models = models
        self.probe = probe
        self.guide = None
        self.rows = []

    def __call__(self, engine, mix, owner, bg, bounds, anchors, index, baseline):
        rate = engine.sample_rate
        if self.guide is None:
            model = CinematicSeparator(self.models / CINEMATIC_MODEL.filename)
            self.guide, _ = _estimates(model, mix, rate)
        start, end = anchors[index]
        sl = slice(round(start * rate), round(end * rate))
        ref = self.guide[sl]
        original = np.zeros_like(ref) if baseline is None else baseline
        for name, wave, mode, first, last, gain in self.cases:
            window, src = insert(wave, ref, first, last, gain, rate)
            for shared in (False, True):
                d, b, x = owner.copy(), bg.copy(), mix.copy()
                d[sl] += (0.27 if shared else 0) * src
                b[sl] += (0.73 if shared else 1) * src
                if mode == "replace":
                    # An approximate replacement: the film estimate is not a clean stem.
                    b[sl] -= ref - owner[sl]
                x[sl] += (d[sl] - owner[sl]) + (b[sl] - bg[sl])
                y = self.probe(engine, x, d, b, bounds, anchors, index)
                moved = y is not None
                if not moved:
                    y = np.zeros_like(ref)
                basis = np.stack((ref, src, bg[sl]), axis=1)[window]
                gains = np.linalg.lstsq(
                    basis, np.stack((y, y - original), axis=1)[window], rcond=None
                )[0][1]
                self.rows.append(
                    {
                        "span": [start, end],
                        "source": name,
                        "mode": mode,
                        "already_in_speaker": shared,
                        "edited": moved,
                        "intruder_gain": float(gains[0]),
                        "paired_gain": float(gains[1]),
                    }
                )
