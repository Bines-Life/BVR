"""Score speaker ownership through returns using a single track map throughout each clip."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.bvr_dialogue_46.score import audio, score, summarize


def power(x):
    return np.mean(
        np.pad(x, (0, (-len(x)) % 320)).astype(float).reshape(-1, 320) ** 2, axis=1
    )


def turn_ownership(ref, outputs):
    target = power(ref)
    active = target > max(10**-5.5, target.max() * 10**-3.5)
    if not active.any():
        raise ValueError("turn has no voiced reference frames")
    if not outputs:
        return [], None
    energy = np.stack([power(x)[active] for x in outputs])
    best = np.argmax(energy, axis=0)
    peak = energy[best, np.arange(len(best))]
    rival = (
        np.partition(energy, -2, axis=0)[-2]
        if len(outputs) > 1
        else np.zeros_like(peak)
    )
    distinct = (peak > np.maximum(10**-5.5, 0.025 * target[active])) & (
        peak > 4 * rival
    )
    fractions = np.bincount(best[distinct], minlength=len(outputs)) / len(best)
    candidate = int(np.argmax(fractions))
    return fractions.tolist(), candidate if fractions[candidate] > 0.5 else None


def analyze(case, record, root):
    refs = [
        audio(root / "cases" / case["id"] / s["reference"]) for s in case["speakers"]
    ]
    outs = [audio(root / p) for p in record["tracks"]]
    roles = [s["role"] for s in case["speakers"]]
    wins = np.zeros((len(roles), len(outs)), dtype=int)
    support = np.zeros_like(wins, dtype=float)
    owners = {r: [] for r in roles}
    turns = []
    for t in case["turns"]:
        i = roles.index(t["role"])
        sl = slice(t["start"], t["end"])
        shares, owner = turn_ownership(refs[i][sl], [x[sl] for x in outs])
        support[i] += shares
        if owner is not None:
            wins[i, owner] += 1
        owners[t["role"]].append(owner)
        turns.append(
            {
                "role": t["role"],
                "start": t["start"],
                "end": t["end"],
                "text": t["text"],
                "owner": owner,
                "support": shares,
            }
        )
    # Lexicographic: correct turns, completely recovered speakers, then frame support.
    lengths = np.array([len(owners[r]) for r in roles])[:, None]
    weights = (wins * (len(roles) + 1) + (wins == lengths)) * (len(turns) + 1) + support
    index, output = linear_sum_assignment(-weights)
    mapping = {r: None for r in roles}
    mapping.update({roles[i]: int(j) for i, j in zip(index, output, strict=True)})
    for t in turns:
        t["correct"] = t["owner"] is not None and t["owner"] == mapping[t["role"]]
    complete = sum(all(t["correct"] for t in turns if t["role"] == r) for r in roles)
    tracks = {r: set(v) - {None} for r, v in owners.items()}
    collision = [
        p["roles"]
        for p in case["pairs"]
        if tracks[p["roles"][0]] & tracks[p["roles"][1]]
    ]
    return {
        "mapping": mapping,
        "owners": owners,
        "turns": turns,
        "correct_turns": sum(t["correct"] for t in turns),
        "both_turns_correct": complete,
        "no_dominant": sum(t["owner"] is None for t in turns),
        "split_roles": [r for r in roles if len(tracks[r]) > 1],
        "target_pairs_sharing_track": collision,
        "perfect": complete == len(roles) and record["predicted"] == case["count"],
    }


def totals(rows):
    return {
        **summarize(rows),
        "speakers": sum(c["count"] for c in rows),
        "turns": sum(len(c["assignment"]["turns"]) for c in rows),
        "correct_turns": sum(c["assignment"]["correct_turns"] for c in rows),
        "both_turns_correct": sum(c["assignment"]["both_turns_correct"] for c in rows),
        "no_dominant": sum(c["assignment"]["no_dominant"] for c in rows),
        "perfect": sum(c["assignment"]["perfect"] for c in rows),
        "target_pair_collision_clips": sum(
            bool(c["assignment"]["target_pairs_sharing_track"]) for c in rows
        ),
    }


def evaluate(root):
    manifest = json.loads((root / "manifest.json").read_text())
    base = score(root)
    lookup = {c["id"]: c for c in manifest["cases"]}
    for row in base["cases"]:
        c = lookup[row["id"]]
        row.update({k: c[k] for k in ("family", "condition", "sequence", "pairs")})
        row["assignment"] = analyze(c, row, root)
    rows = base["cases"]
    base["total"] = totals(rows)
    base["groups"] = {
        axis: {
            str(v): totals([r for r in rows if r[axis] == v])
            for v in sorted({r[axis] for r in rows})
        }
        for axis in ("condition", "count", "language")
    }
    return base


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    result = evaluate(args.root)
    (args.root / "scores.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + chr(10)
    )
    print(result["groups"]["condition"])
