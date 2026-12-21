"""Export actual AMI headset mixtures without passing annotation or count to BVR."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.models import file_sha256

# Annotated 8 s excerpts selected before inference. Order: solo, turns, overlap, three.
STARTS = {
    "EN2002b": (48.5, 615, 886.5, 1399.5),
    "TS3003a": (66, 1361, 831, 1041),
    "ES2004c": (101.5, 609.5, 1451.5, 531.5),
}
ADDITIONAL = {
    "ES2004b": (67, 2134.5, 513.5, 1813),
    "TS3003b": (61, 1733, 2037.5, 1461.5),
    "IS1009a": (67.5, 601.5, 582.5, 325.5),
}
UNSEEN = {
    "ES2011c": (75, 821, 767.5, 1253),
    "IB4010": (60, 139, 1881, 1135.5),
    "TS3004d": (65, 953, 2423.5, 1298.5),
}
GROUPS = {"original": STARTS, "additional": ADDITIONAL, "unseen": UNSEEN}
VALIDATION_SHA256 = "28c1344d598c6dde0dc9ffc95b740f21c28a8aea1fe975357b2ffdb44d449ae1"
SHARD_SHA256 = "d0d57a08d591f0eb22a039e9c7da87715735b6fe13ff87f79268a5d9bd960b1a"


def excerpts(shard: Path, *, group: str = "original"):
    import pyarrow.parquet as pq

    starts = GROUPS[group]
    expected = VALIDATION_SHA256 if group == "unseen" else SHARD_SHA256
    if file_sha256(shard) != expected:
        raise ValueError(f"unexpected AMI IHM shard for {group}")
    seen = set()
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        meeting = row["audio"]["path"].split(".")[0]
        if meeting not in starts or meeting in seen:
            continue
        audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if rate != 16000 or audio.ndim != 1:
            raise ValueError("expected a 16 kHz mono headset mix")
        ids = sorted(set(row["speakers"]))
        events = list(
            zip(
                row["timestamps_start"],
                row["timestamps_end"],
                row["speakers"],
                strict=True,
            )
        )
        for kind, start in zip(
            ("single", "turns", "duet", "three"), starts[meeting], strict=True
        ):
            lo = round(start * 50)
            labels = np.zeros((len(ids), 400), dtype=bool)
            for s, e, who in events:
                a, b = max(0, round(s * 50) - lo), min(400, round(e * 50) - lo)
                if a < b:
                    labels[ids.index(who), a:b] = True
            keep = labels.any(axis=1)
            yield (
                f"{meeting}-{kind}",
                audio[lo * 320 : (lo + 400) * 320],
                labels[keep],
                [i for i, k in zip(ids, keep, strict=True) if k],
            )
        seen.add(meeting)
        if seen == starts.keys():
            return
    raise ValueError(f"missing meetings: {starts.keys() - seen}")


def activity_metrics(mix, estimates, labels):
    """One assignment for the excerpt; count silent, duplicated and missing outputs."""
    n = labels.shape[1]

    def power(x):
        frames = np.asarray(x, dtype=float).reshape(-1, n, 320)
        return np.mean(frames**2, axis=-1)

    orig = power(mix)[0]
    wave = power(estimates)
    floor = np.maximum(10 ** (-55 / 10), 0.025 * orig)
    on = wave > np.maximum(floor, 10 ** (-35 / 10) * wave.max(axis=1, keepdims=True))
    # At a solo anchor the assigned track must be audible and dominate every rival by 6 dB.
    others = (
        np.stack(
            [
                np.maximum.reduce(np.delete(wave, j, axis=0), axis=0, initial=0)
                for j in range(len(wave))
            ]
        )
        if len(wave)
        else wave
    )
    dominant = on & (wave > 4 * others)
    counts = labels.sum(0)
    target = labels & (counts == 1)
    pred = dominant & (counts <= 1)
    tp = target.astype(float) @ pred.T
    precision = tp / np.maximum(1, pred.sum(1))
    recall = tp / np.maximum(1, target.sum(1)[:, None])
    f1 = 2 * tp / np.maximum(1, target.sum(1)[:, None] + pred.sum(1))
    i, j = linear_sum_assignment(-f1)
    matches = [
        {"track": None, "solo_precision": 0.0, "solo_recall": 0.0, "solo_f1": 0.0}
        for _ in labels
    ]
    for k, t in zip(i, j, strict=True):
        matches[k] = {
            "track": int(t),
            "solo_precision": float(precision[k, t]),
            "solo_recall": float(recall[k, t]),
            "solo_f1": float(f1[k, t]),
        }
    ov = counts >= 2
    return {
        "expected": len(labels),
        "count": len(wave),
        "people": matches,
        "solo_macro_f1": float(np.mean([m["solo_f1"] for m in matches])),
        "overlap_count_agreement": float(np.mean(on.sum(0)[ov] == counts[ov]))
        if ov.any()
        else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--group", choices=tuple(GROUPS), default="original")
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--refine-crowded-speech", action="store_true")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    engine = Decomposer(
        DecompositionConfig(
            auto_download=False,
            num_threads=args.threads,
            refine_crowded_speech=args.refine_crowded_speech,
        ),
        models_dir=args.models_dir,
    )
    results = {}
    for name, mix, labels, people in excerpts(args.shard, group=args.group):
        dest = args.output / name
        proj = engine.decompose((mix, 16000), dest)
        tracks = [t for t in proj.tracks if t.kind is TrackKind.SPEECH]
        waves = [sf.read(dest / t.file, dtype="float32")[0] for t in tracks]
        results[name] = {
            **activity_metrics(mix, waves, labels),
            "reference_ids": people,
            "tracks": [t.track_id for t in tracks],
            "route": proj.metadata["separation_route"],
        }
    (args.output / "report.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
