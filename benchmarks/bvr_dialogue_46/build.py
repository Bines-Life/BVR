"""Build 46 deterministic mono mixes and aligned speaker references from pinned test shards."""

import argparse
import hashlib
import io
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import lfilter

RATE = 16000
SEED = 46112510
LIBRI = "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/"
AISHELL = "https://huggingface.co/datasets/TwinkStart/AISHELL-1/resolve/2a509ef3a7a88d3234205eaeecba39fdd9d50518/"
SHARDS = {
    "en": LIBRI + "clean/test/0000.parquet",
    **{f"zh{i}": AISHELL + f"data/test-0000{i}-of-00003.parquet" for i in (0, 2)},
}


def pool(cache, lang):
    rng = random.Random(SEED + int(lang == "zh"))
    speakers = defaultdict(list)
    for key, url in SHARDS.items():
        if not key.startswith(lang):
            continue
        path = cache / f"{key}.parquet"
        if not path.exists():
            part = path.with_suffix(".download")
            urllib.request.urlretrieve(url, part)
            part.replace(path)
        table = pq.read_table(path)
        for row in table.to_pylist():
            name = row["id"] if lang == "en" else row["name"]
            speaker = (
                str(row["speaker_id"])
                if lang == "en"
                else row["WavPath"].split("/")[-2]
            )
            raw = row["audio"]["bytes"]
            with sf.SoundFile(io.BytesIO(raw)) as audio:
                duration = len(audio) / audio.samplerate
                if (
                    audio.channels != 1
                    or audio.samplerate != RATE
                    or not 2.25 <= duration <= 6.5
                ):
                    continue
            speakers[speaker].append((name, row["text"], key, raw))
    order = sorted(speakers)
    for sp in order:
        rng.shuffle(speakers[sp])
    rng.shuffle(order)
    usage = Counter()

    def choose(n):
        candidates = [sp for sp in order if speakers[sp]]
        rng.shuffle(candidates)
        selected = sorted(candidates, key=usage.__getitem__)[:n]
        if len(selected) != n:
            raise ValueError("too few distinct speakers")
        utterances = []
        for sp in selected:
            usage[sp] += 1
            name, text, key, raw = speakers[sp].pop()
            x, _ = sf.read(io.BytesIO(raw), dtype="float32")
            # Preserve the full utterance. Trim only outer silence with a generous margin.
            active = np.flatnonzero(np.abs(x) > np.max(np.abs(x)) * 0.015)
            lo, hi = max(0, active[0] - 2400), min(len(x), active[-1] + 2401)
            x = x[lo:hi]
            meta = {
                "speaker": sp,
                "utterance": name,
                "text": text,
                "shard": key,
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                "trim_samples": [int(lo), int(hi)],
            }
            utterances.append((x, meta))
        return utterances

    return choose


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype="float64"))))


def bed(kind, n, rng):
    if kind == "noise":
        return lfilter([1], [1, -0.92], rng.normal(size=n)) + 0.2 * rng.normal(size=n)
    if kind == "instrumental":
        t = np.arange(n) / RATE
        beat = 0.42
        chord = np.array(
            [130.813, 164.814, 195.998, 246.942, 146.832, 174.614, 220.0, 261.626]
        )
        note = chord[(t / beat).astype(int) % len(chord)]
        phase = 2 * np.pi * np.cumsum(note) / RATE
        within = np.mod(t, beat)
        env = (1 - np.exp(-within * 80)) * np.exp(-within * 6)
        return env * (
            np.sin(phase) + 0.33 * np.sin(2 * phase) + 0.16 * np.sin(3 * phase)
        )
    return np.zeros(n)


def write_case(root, idx, k, j, choose, lang):
    name = f"BVR-{idx + 1:03d}"
    folder = root / "cases" / name
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + idx)
    kind = ("clean", "noise", "echo", "instrumental")[(j // 2 + j % 2 + k) % 4]
    timing = (
        "solo"
        if k == 1
        else ("turns", "staggered", "simultaneous", "quiet_overlap", "staggered")[j % 5]
    )
    # Rotate the background relative to turn timing across speaker groups.
    sources = choose(k)
    if timing == "quiet_overlap":
        sources.sort(key=lambda it: -len(it[0]))
    tracks, starts, metadata = [], [], []
    for i, (x, meta) in enumerate(sources):
        if i == 0 or timing == "simultaneous":
            start = RATE // 8
        elif timing == "turns":
            start = starts[-1] + len(tracks[-1]) + RATE // 5
        else:
            start = starts[-1] + round(
                len(tracks[-1]) * (0.36 if timing == "staggered" else 0.29)
            )
        db = -10.0 if i == k - 1 and timing == "quiet_overlap" else -1.5 * i
        x = x.astype("float64") * (0.06 / rms(x)) * 10 ** (db / 20)
        if kind == "echo":
            delay = round(RATE * (0.075 + 0.013 * i))
            dry = x
            x = np.pad(dry, (0, 2 * delay))
            x[delay : delay + len(dry)] += 0.36 * dry
            x[2 * delay :] += 0.17 * dry
        starts.append(start)
        tracks.append(x)
        metadata.append(
            {
                **meta,
                "start_sample": start,
                "relative_db": db,
                "reference": f"ref-{i + 1}.wav",
            }
        )
    length = max(s + len(x) for s, x in zip(starts, tracks)) + RATE // 5
    refs = np.zeros((k, length))
    for i, (start, x) in enumerate(zip(starts, tracks)):
        refs[i, start : start + len(x)] = x
    speech = refs.sum(axis=0)
    bg = bed(kind, length, rng)
    snr = (4, 10)[(j // 4) % 2] if kind in ("noise", "instrumental") else None
    if snr is not None:
        bg *= rms(speech) * 10 ** (-snr / 20) / rms(bg)
    mix = speech + bg
    scale = min(1.0, 0.9 / max(abs(mix).max(), abs(refs).max(), abs(bg).max()))
    for path, signal in [
        ("mix.wav", mix),
        ("background.wav", bg),
        *[(m["reference"], r) for m, r in zip(metadata, refs)],
    ]:
        sf.write(
            folder / path, (scale * signal).astype("float32"), RATE, subtype="FLOAT"
        )
    return {
        "id": name,
        "language": lang,
        "count": k,
        "timing": timing,
        "background": kind,
        "snr_db": snr,
        "duration_s": length / RATE,
        "mixture_pcm_sha256": hashlib.sha256(
            (scale * mix).astype("<f4").tobytes()
        ).hexdigest(),
        "speakers": metadata,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if (args.output / "cases").exists():
        parser.error("choose a new output directory to avoid replacing cases")
    choose = {lang: pool(args.cache, lang) for lang in ("en", "zh")}
    cases = []
    for k, number in ((1, 11), (2, 25), (3, 10)):
        for j in range(number):
            lang = ("zh", "en")[len(cases) % 2]
            cases.append(write_case(args.output, len(cases), k, j, choose[lang], lang))
    data = {"seed": SEED, "sample_rate": RATE, "source_shards": SHARDS, "cases": cases}
    (args.output / "manifest.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + chr(10)
    )
    print(len(cases), "cases,", sum(c["count"] for c in cases), "reference tracks")
