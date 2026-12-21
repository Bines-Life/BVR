"""Score exported speech tracks and ASR without dropping missing or additional speakers."""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr.evaluation.separation import si_sdr


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    units, word = [], []
    for i, ch in enumerate(text):
        name = unicodedata.name(ch, "")
        single = (
            name.startswith(("CJK ", "HIRAGANA ", "KATAKANA ", "HANGUL "))
            and ch.isalnum()
        )
        internal = (
            ch == "'"
            and i > 0
            and i + 1 < len(text)
            and text[i - 1].isalnum()
            and text[i + 1].isalnum()
        )
        if not single and (ch.isalnum() or internal):
            word.append(ch)
        else:
            if word:
                units.append("".join(word))
                word = []
            if single:
                units.append(ch)
    if word:
        units.append("".join(word))
    return units


def edits(left, right):
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        row = [i]
        for j, b in enumerate(right, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = row
    return previous[-1]


def matched_edits(refs, hyps):
    n = max(len(refs), len(hyps))
    r = [tokens(s) for s in refs] + [[] for _ in range(n - len(refs))]
    h = [tokens(s) for s in hyps] + [[] for _ in range(n - len(hyps))]
    costs = np.array([[edits(a, b) for b in h] for a in r])
    rows, cols = linear_sum_assignment(costs)
    return int(costs[rows, cols].sum()), [
        int(j) if j < len(hyps) else None for j in cols[: len(refs)]
    ]


def summarize(rows):
    k = len(rows)
    total = sum(c["units"] for c in rows)
    result = {
        "clips": k,
        "count_correct": sum(c["predicted"] == c["count"] for c in rows),
        "under": sum(c["predicted"] < c["count"] for c in rows),
        "over": sum(c["predicted"] > c["count"] for c in rows),
        "all_8db": sum(c["all_8db"] for c in rows),
        "reference_units": total,
    }
    for role in ("output", "mix", "source"):
        err = sum(c["errors"][role] for c in rows)
        result[role + "_errors"] = err
        result[role + "_pi_wer"] = err / total
    return result


def audio(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim != 1 or sr != 16000:
        raise ValueError(str(path))
    return x


def transcript(path, root, trans, language):
    item = trans[path.relative_to(root).as_posix()]
    if (
        item["lang"] != language
        or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]
    ):
        raise ValueError(f"stale ASR: {path}")
    return item["text"]


def score(root):
    manifest = json.loads((root / "manifest.json").read_text())
    trans = {}
    settings = None
    for stage in ("sources", "outputs"):
        asr = json.loads((root / f"asr-{stage}.json").read_text())
        if settings and settings != asr["settings"]:
            raise ValueError("inconsistent ASR settings")
        settings = asr["settings"]
        trans.update(asr["files"])
    rows = []
    for c in manifest["cases"]:
        case_id = c["id"]
        case = root / "cases" / case_id
        project = root / "projects" / case_id
        timeline = json.loads((project / "timeline.json").read_text())
        run = json.loads((project / "run.json").read_text())

        mixpath = case / "mix.wav"
        mix = audio(mixpath)
        if (
            hashlib.sha256(mixpath.read_bytes()).hexdigest()
            != run["inputs"]["mix_sha256"]
            or hashlib.sha256(mix.astype("<f4").tobytes()).hexdigest()
            != c["mixture_pcm_sha256"]
        ):
            raise ValueError(f"wrong input to BVR: {case_id}")
        refpaths = [case / s["reference"] for s in c["speakers"]]
        ref = [audio(p) for p in refpaths]
        txt = [s["text"] for s in c["speakers"]]
        outpaths = [
            project / t["file"] for t in timeline["tracks"] if t["kind"] == "speech"
        ]
        out = [audio(p) for p in outpaths]
        if any(len(x) != len(mix) for x in [*ref, *out]):
            raise ValueError(f"length mismatch: {case_id}")
        if np.max(np.abs(mix - sum(ref) - audio(case / "background.wav"))) > 1e-6:
            raise ValueError(f"mixture reconstruction failed: {case_id}")
        # Count audible exports; all exported speech tracks still enter both assignments.
        predicted = sum(bool(np.max(np.abs(x)) > 1e-5) for x in out)
        hypotheses = {
            "output": [transcript(p, root, trans, c["language"]) for p in outpaths],
            "mix": [transcript(mixpath, root, trans, c["language"])],
            "source": [transcript(p, root, trans, c["language"]) for p in refpaths],
        }
        assignments = {role: matched_edits(txt, h) for role, h in hypotheses.items()}
        denom = sum(len(tokens(t)) for t in txt)
        scores = [None] * len(ref)
        if out:
            mat = np.array([[si_sdr(h, r) for h in out] for r in ref])
            ri, hi = linear_sum_assignment(-mat)
            for i, j in zip(ri, hi):
                scores[i] = float(mat[i, j])
        passed = predicted == len(ref) and all(v is not None and v >= 8 for v in scores)
        rows.append(
            {
                k: c[k]
                for k in (
                    "id",
                    "count",
                    "language",
                    "timing",
                    "background",
                    "snr_db",
                    "duration_s",
                )
            }
            | {
                "predicted": predicted,
                "units": denom,
                "errors": {k: v[0] for k, v in assignments.items()},
                "asr_assignment": assignments["output"][1],
                "si_sdr_db": scores,
                "all_8db": passed,
                "reference_text": txt,
                "asr_text": hypotheses,
                "tracks": [str(p.relative_to(root)) for p in outpaths],
                "runtime_s": run["runtime_s"],
                "warnings": timeline.get("warnings", []),
            }
        )
    groups = {
        axis: {
            str(value): summarize([c for c in rows if c[axis] == value])
            for value in sorted({c[axis] for c in rows})
        }
        for axis in ("count", "timing", "background", "language")
    }
    return {"asr": settings, "total": summarize(rows), "groups": groups, "cases": rows}


def simplified_chinese(rows):
    """Measure the effect of ASR script choice while keeping primary scores intact."""
    from opencc import OpenCC

    converter = OpenCC("t2s")
    adjusted = []
    for row in rows:
        if row["language"] != "zh":
            continue
        refs = [converter.convert(text) for text in row["reference_text"]]
        errors = {}
        for role, hyps in row["asr_text"].items():
            normalized = [converter.convert(text) for text in hyps]
            errors[role] = matched_edits(refs, normalized)[0]
        units = sum(len(tokens(text)) for text in refs)
        row["simplified_zh_errors"] = errors
        adjusted.append({**row, "errors": errors, "units": units})
    return summarize(adjusted)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--simplified-zh",
        action="store_true",
        help="also report Mandarin scores with OpenCC t2s",
    )
    args = p.parse_args()
    data = score(args.root)
    if args.simplified_zh:
        data["simplified_zh"] = simplified_chinese(data["cases"])
    (args.root / "scores.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + chr(10)
    )
    print(data["total"])
