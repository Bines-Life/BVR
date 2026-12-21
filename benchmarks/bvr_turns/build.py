"""Build matched turn-taking sessions using disjoint voiceprint and dialogue sentences."""

import argparse
import hashlib
import io
import itertools
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.io import wavfile

from bvr.config import EngineConfig
from bvr.embedding import CamPlusEmbedder, l2_normalize

RATE = 16000
PREVIOUS = Path(__file__).resolve().parents[1] / "bvr_dialogue_46" / "manifest.json"
SEQUENCES = {
    "2": "ABAB",
    "3": "ABCBAC",
    "4": "ABACDBDC",
    "5": "ABCDAECBED",
    "trio": "ABCACB",
}
MODELS = {
    "camp": "campplus_zh-cn_16k.onnx",
    "wespeaker": "wespeaker_en_voxceleb_resnet34_LM.onnx",
}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + chr(10))


@dataclass
class Sentence:
    uid: str
    shard: str
    text: str
    raw: bytes
    seconds: float

    def decode(self):
        signal, _ = sf.read(io.BytesIO(self.raw), dtype="float32")
        audible = np.flatnonzero(np.abs(signal) > 0.012 * np.max(np.abs(signal)))
        lo = max(0, int(audible[0]) - 1280)
        hi = min(len(signal), int(audible[-1]) + 1281)
        x = signal[lo:hi]
        return x, {
            "utterance": self.uid,
            "shard": self.shard,
            "text": self.text,
            "source_sha256": hashlib.sha256(self.raw).hexdigest(),
            "trim_samples": [lo, hi],
        }


def stock(cache, shards, lang, exclude):
    groups = defaultdict(list)
    for key, url in shards.items():
        if not key.startswith(lang):
            continue
        f = cache / (key + ".parquet")
        if not f.exists():
            tmp = f.with_suffix(".download")
            urlretrieve(url, tmp)
            tmp.replace(f)
        for batch in pq.ParquetFile(f).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                uid = row["id"] if lang == "en" else row["name"]
                speaker = (
                    str(row["speaker_id"])
                    if lang == "en"
                    else row["WavPath"].split("/")[-2]
                )
                if uid in exclude:
                    continue
                raw = row["audio"]["bytes"]
                with sf.SoundFile(io.BytesIO(raw)) as a:
                    secs = len(a) / a.samplerate
                    if (
                        a.samplerate != RATE
                        or a.channels != 1
                        or not 2.1 <= secs <= 6.8
                    ):
                        continue
                groups[speaker].append(Sentence(uid, key, row["text"], raw, secs))
    probes = {}
    dialogue = {}
    for sp, items in sorted(groups.items()):
        items.sort(
            key=lambda u: hashlib.sha256(("BVR-turns-v1/" + u.uid).encode()).digest()
        )
        selected = [u for u in items if u.seconds >= 3.1][:4]
        ids = {u.uid for u in selected}
        rest = [u for u in items if u.uid not in ids and u.seconds <= 5.8]
        if len(selected) == 4 and len(rest) >= 9:
            probes[sp] = selected
            dialogue[sp] = rest
    return probes, dialogue


def extract_bank(probes, models):
    ids = sorted(probes)
    cosine = {}
    ranks = {}
    metadata = {}
    for m, (key, model) in enumerate(models.items()):
        templates = []
        for sp in ids:
            chosen = probes[sp][m * 2 : m * 2 + 2]
            vectors = [model.embed(u.decode()[0]) for u in chosen]
            templates.append(l2_normalize(np.mean(vectors, axis=0)))
            metadata.setdefault(sp, {})[key] = [u.decode()[1] for u in chosen]
        matrix = np.asarray(templates) @ np.asarray(templates).T
        upper = np.sort(matrix[np.triu_indices(len(ids), 1)])
        cosine[key] = matrix
        ranks[key] = np.searchsorted(upper, matrix, side="right") / len(upper)
    return ids, cosine, ranks, metadata


def nearest(items, target):
    idx = min(range(len(items)), key=lambda i: abs(items[i].seconds - target))
    return items.pop(idx)


def make_family(root, lang, layout, ids, cosine, ranks, pool, used, models):
    sequence = SEQUENCES[layout]
    k = len(set(sequence))
    close_count = 3 if layout == "trio" else 2
    candidates = [i for i, sp in enumerate(ids) if len(pool[sp]) >= 2]
    strength = np.minimum(ranks["camp"], ranks["wespeaker"])

    def pair_values(group):
        return list(itertools.combinations(group, 2))

    # For ordinary two-voice contrasts use a fresh anchor and partner per language.
    fresh = [i for i in candidates if i not in used] if close_count == 2 else candidates
    related = max(
        itertools.combinations(fresh, close_count),
        key=lambda g: min(strength[a, b] for a, b in pair_values(g)),
    )
    if close_count == 2:
        used.update(related)
    anchor = related[0]
    remaining = [i for i in candidates if i not in related]

    def distance_to_median(g):
        return max(
            abs(matrix[a, b] - 0.5)
            for matrix in ranks.values()
            for a, b in pair_values((anchor, *g))
        )

    replace = min(
        itertools.combinations(remaining, close_count - 1), key=distance_to_median
    )
    outsiders = [i for i in remaining if i not in replace]
    outsiders.sort(key=lambda i: max(strength[i, j] for j in (*related, *replace)))
    others = outsiders[: k - close_count]
    lineups = {"similar": [*related, *others], "ordinary": [anchor, *replace, *others]}
    audio_by_id = {}
    words_by_id = {}
    for role in range(k):
        hard = lineups["similar"][role]
        ctl = lineups["ordinary"][role]
        targets = [3.05 + 0.20 * ((role + turn + k) % 5) for turn in range(2)]
        hard_lines = [nearest(pool[ids[hard]], d) for d in targets]
        recordings = {hard: hard_lines}
        if ctl != hard:
            recordings[ctl] = [nearest(pool[ids[ctl]], u.seconds) for u in hard_lines]
        for who, lines in recordings.items():
            audio_by_id[who] = []
            words_by_id[who] = []
            for u in lines:
                x, meta = u.decode()
                amp = np.abs(x)
                active = x[amp > 0.045 * amp.max()]
                gain = min(
                    0.062 / np.sqrt(np.mean(active.astype(float) ** 2)),
                    0.83 / amp.max(),
                )
                audio_by_id[who].append((x * gain).astype("float32"))
                words_by_id[who].append({**meta, "gain": float(gain)})
    # Both variants share all turn onsets. The shorter replacement ends in silence.
    pos = 2400
    occurrence = defaultdict(int)
    slots = []
    for t, letter in enumerate(sequence):
        role = ord(letter) - 65
        which = occurrence[role]
        occurrence[role] += 1
        slots.append((role, which, pos))
        longest = max(len(audio_by_id[line[role]][which]) for line in lineups.values())
        gap = (0.12, 0.32, 0.08, 0.55, 0.18)[t % 5]
        pos += longest + round(gap * RATE)
    assert all(x == 2 for x in occurrence.values())
    # Measure actual test voices after selection; these scores never choose a case.
    held = {
        key: {
            who: l2_normalize(
                np.mean([model.embed(x) for x in audio_by_id[who]], axis=0)
            )
            for who in {*related, *replace}
        }
        for key, model in models.items()
    }
    family = f"{lang.upper()}-{layout.upper()}"
    result = []
    for condition, line in lineups.items():
        name = f"TURN-{family}-{condition.upper()}"
        folder = root / "cases" / name
        folder.mkdir(parents=True)
        refs = np.zeros((k, pos), dtype="float32")
        turns = []
        per_text = [[] for _ in range(k)]
        for role, which, start in slots:
            who = line[role]
            x = audio_by_id[who][which]
            meta = words_by_id[who][which]
            end = start + len(x)
            refs[role, start:end] = x
            per_text[role].append(meta["text"])
            turns.append(
                {
                    "role": chr(65 + role),
                    "speaker": ids[who],
                    "start": start,
                    "end": end,
                    **meta,
                }
            )
        mix = refs.sum(0)
        wavfile.write(folder / "mix.wav", RATE, mix)
        wavfile.write(folder / "background.wav", RATE, np.zeros_like(mix))
        sp_meta = []
        for role, (who, audio) in enumerate(zip(line, refs, strict=True)):
            ref = f"ref-{role + 1}.wav"
            wavfile.write(folder / ref, RATE, audio)
            sp_meta.append(
                {
                    "role": chr(65 + role),
                    "speaker": ids[who],
                    "reference": ref,
                    "text": " ".join(per_text[role]),
                }
            )
        pairs = []
        for i, j in pair_values(range(close_count)):
            a, b = line[i], line[j]
            pairs.append(
                {
                    "roles": chr(65 + i) + chr(65 + j),
                    "selection_cosine": {
                        key: float(mat[a, b]) for key, mat in cosine.items()
                    },
                    "selection_percentile": {
                        key: float(mat[a, b]) for key, mat in ranks.items()
                    },
                    "test_cosine": {key: float(v[a] @ v[b]) for key, v in held.items()},
                }
            )
        result.append(
            {
                "id": name,
                "family": family,
                "condition": condition,
                "language": lang,
                "count": k,
                "timing": "turns",
                "background": "clean",
                "snr_db": None,
                "duration_s": len(mix) / RATE,
                "sequence": sequence,
                "pairs": pairs,
                "turns": turns,
                "speakers": sp_meta,
                "mixture_pcm_sha256": hashlib.sha256(
                    mix.astype("<f4").tobytes()
                ).hexdigest(),
            }
        )
    return result


def build(root, cache, modelroot):
    previous = json.loads(PREVIOUS.read_text())
    shards = previous["source_shards"].copy()
    shards["zh1"] = shards["zh0"].replace("00000-of", "00001-of")
    exclude = {s["utterance"] for c in previous["cases"] for s in c["speakers"]}
    cache.mkdir(parents=True, exist_ok=True)
    models = {
        key: CamPlusEmbedder(modelroot / name, EngineConfig(num_threads=2))
        for key, name in MODELS.items()
    }
    metadata = {}
    cases = []
    for lang in ("zh", "en"):
        probes, pool = stock(cache, shards, lang, exclude)
        ids, cosine, ranks, probe_meta = extract_bank(probes, models)
        used = set()
        metadata[lang] = {
            "speakers": len(ids),
            "pairs": len(ids) * (len(ids) - 1) // 2,
            "probes": probe_meta,
        }
        for layout in SEQUENCES:
            cases.extend(
                make_family(root, lang, layout, ids, cosine, ranks, pool, used, models)
            )
        print(lang, len(ids), "calibration speakers", flush=True)
    save(
        root / "manifest.json",
        {
            "sample_rate": RATE,
            "source_shards": shards,
            "calibration_models": {
                k: {
                    "file": v,
                    "sha256": hashlib.sha256((modelroot / v).read_bytes()).hexdigest(),
                }
                for k, v in MODELS.items()
            },
            "cases": cases,
        },
    )
    save(root / "calibration.json", metadata)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("models", type=Path)
    args = p.parse_args()
    if (args.root / "cases").exists():
        p.error("choose a new output directory")
    build(args.root, args.cache, args.models)
