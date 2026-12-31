"""Speaker-disjoint calibration on local AISHELL-1 / LibriSpeech shards (no downloads).

extract SOURCES MODELS bank.npz; score bank.npz. The bank contains voice embeddings,
not required by inference: keep it local and out of git. Scripts never save audio.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt


def extract(src, models, out):
    import pyarrow.parquet as pq
    import soundfile as sf

    from bvr.audio import normalize_level
    from bvr.config import EngineConfig
    from bvr.embedding import CamPlusEmbedder
    from bvr.models.manifest import ERES2NET_BASE_MODEL, WESPEAKER_EN_R34_LM_MODEL

    nets = [
        CamPlusEmbedder(models / m.filename, EngineConfig(num_threads=2))
        for m in (ERES2NET_BASE_MODEL, WESPEAKER_EN_R34_LM_MODEL)
    ]
    filt = butter(4, [280, 3300], btype="bandpass", fs=16000, output="sos")
    banks = {}
    for lang in ("en", "zh"):
        groups = {}
        for path in sorted(src.glob(lang + "*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=48,
                columns=["audio", "speaker_id", "id"]
                if lang == "en"
                else ["audio", "WavPath", "name"],
            ):
                for row in batch.to_pylist():
                    sp = (
                        str(row["speaker_id"])
                        if lang == "en"
                        else row["WavPath"].split("/")[-2]
                    )
                    uid = row["id"] if lang == "en" else row["name"]
                    raw = row["audio"]["bytes"]
                    key = hashlib.sha256(("identity-v1/" + uid).encode()).hexdigest()
                    with sf.SoundFile(io.BytesIO(raw)) as f:
                        if (
                            f.samplerate != 16000
                            or f.channels != 1
                            or not 2.5 <= len(f) / 16000 <= 8
                        ):
                            continue
                    pool = groups.setdefault(sp, {})
                    pool[key] = raw
                    if len(pool) > 8:
                        del pool[max(pool)]
        for sp, pool in sorted(groups.items()):
            if len(pool) != 8:
                continue
            views = []
            for n, (key, raw) in enumerate(sorted(pool.items())):
                y, _ = sf.read(io.BytesIO(raw), dtype="float32")
                y = y[(len(y) - 32000) // 2 :][:32000]
                clean = y.copy()
                # Distinct utterances on opposite sides; controlled channel shift, 8 dB white noise.
                if n >= 4:
                    y = sosfilt(filt, y)
                    rng = np.random.default_rng(int(key[:8], 16))
                    y = y + rng.normal(size=len(y)) * np.sqrt(np.mean(y * y)) * 10 ** (
                        -8 / 20
                    )
                from bvr.decomposer.identity_review import model_vectors

                def emb(x):
                    return model_vectors(
                        [net.embed for net in nets],
                        normalize_level(x.astype("float32")),
                        16000,
                    )

                clean_view = emb(clean)
                views.append([clean_view, emb(y) if n >= 4 else clean_view])
            banks[lang + "_" + sp] = np.array(views)
        print(lang, len(groups), flush=True)
    with out.open("xb") as f:
        np.savez_compressed(f, **banks)


def folds(keys):
    dev = []
    test = []
    for lang in ("en", "zh"):
        speakers = sorted(
            (k for k in keys if k.startswith(lang + "_")),
            key=lambda k: hashlib.sha256(("fold1/" + k).encode()).digest(),
        )
        dev.extend(speakers[::2])
        test.extend(speakers[1::2])
    return dev, test


def trial_rows(bank, ids, view):
    from bvr.decomposer.identity_review import pair_evidence, profile

    prof = {
        s: [profile(bank[s][t, view], np.ones(4)) for t in (slice(0, 4), slice(4, 8))]
        for s in ids
    }
    for left in ids:
        for right in ids:
            if left.split("_")[0] != right.split("_")[0]:
                continue
            yield left == right, pair_evidence(prof[left][0], prof[right][1])


def score(bank):
    from bvr.decomposer.identity_review import (
        MERGE_FLOOR,
        SPLIT_CEILING,
        passes_pair,
        split_labels,
    )

    dev, test = folds(bank.files)
    for fold, ids in [("dev", dev), ("holdout", test)]:
        for v, view in enumerate(("clean", "shift")):
            rows = list(trial_rows(bank, ids, v))
            summary = {}
            for ea, we in (
                (0.6, 0.45),
                (0.68, 0.55),
                MERGE_FLOOR,
                (0.75, 0.60),
                (0.80, 0.65),
                (0.92, 0.92),
            ):
                summary[f"{ea:.2f}/{we:.2f}"] = [
                    sum(passes_pair(e, (ea, we)) for y, e in rows if y == truth)
                    for truth in (False, True)
                ]
            # Mixed tracks have four recurring utterances of each person; all single-person controls use eight distinct utterances.
            splits = [
                (
                    True,
                    split_labels(
                        np.concatenate([bank[a][:4, v], bank[b][4:, v]]), np.ones(8)
                    ),
                    a,
                    b,
                )
                for a, b in combinations(ids, 2)
                if a.split("_")[0] == b.split("_")[0]
            ]
            exact = sum(
                z is not None
                and len(set(z[:4])) == len(set(z[4:])) == 1
                and z[0] != z[4]
                for _, z, _, _ in splits
            )
            false = sum(
                split_labels(bank[a][:, v], np.ones(8)) is not None for a in ids
            )
            print(
                json.dumps(
                    {
                        "fold": fold,
                        "view": view,
                        "speakers": len(ids),
                        "negative": sum(not y for y, _ in rows),
                        "positive": len(ids),
                        "merge_FP_TP": summary,
                        "split_ceiling": SPLIT_CEILING,
                        "mixed": len(splits),
                        "splits": sum(z is not None for _, z, _, _ in splits),
                        "exact_splits": int(exact),
                        "single_false_splits": false,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("extract")
    a.add_argument("sources", type=Path)
    a.add_argument("models", type=Path)
    a.add_argument("bank", type=Path)
    sub.add_parser("score").add_argument("bank", type=Path)
    args = p.parse_args()
    if args.action == "extract":
        extract(args.sources, args.models, args.bank)
    else:
        with np.load(args.bank) as data:
            score(data)
