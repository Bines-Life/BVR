"""按话轮检查声纹归属，每段只有一套从头用到尾的全局轨道映射喵，中途换映射可不算数。"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.bvr_dialogue_46.score import audio, score, summarize


def power(x):
    """按 320 点（20 ms）分帧算平均功率，尾部补零对齐整帧喵。"""
    return np.mean(
        np.pad(x, (0, (-len(x)) % 320)).astype(float).reshape(-1, 320) ** 2, axis=1
    )


def turn_ownership(ref, outputs):
    """找出某个话轮里参考说话人的主输出轨，返回各轨占比和唯一主轨下标（不过半就返回 None）喵。"""
    target = power(ref)
    # 只统计参考轨里真的有声音的帧；阈值取绝对下限 -55 dBFS 和相对最大值 -35 dB 的较大者。
    active = target > max(10**-5.5, target.max() * 10**-3.5)
    if not active.any():
        raise ValueError("turn has no voiced reference frames")
    if not outputs:
        return [], None
    energy = np.stack([power(x)[active] for x in outputs])
    best = np.argmax(energy, axis=0)
    peak = energy[best, np.arange(len(best))]
    # 每帧第二大声的输出轨能量，用来判断主轨是不是“明显占优”而不是勉强赢一点喵。
    rival = (
        np.partition(energy, -2, axis=0)[-2]
        if len(outputs) > 1
        else np.zeros_like(peak)
    )
    # 一帧算被“清晰占有”需要同时满足：绝对能量下限、参考能量的 2.5%，以及比次高轨高 4 倍。
    distinct = (peak > np.maximum(10**-5.5, 0.025 * target[active])) & (
        peak > 4 * rival
    )
    fractions = np.bincount(best[distinct], minlength=len(outputs)) / len(best)
    candidate = int(np.argmax(fractions))
    return fractions.tolist(), candidate if fractions[candidate] > 0.5 else None


def analyze(case, record, root):
    """对一条用例逐个话轮判定主轨，再用匈牙利算法求全局的一一映射和正确轮数喵。"""
    refs = [
        audio(root / "cases" / case["id"] / s["reference"]) for s in case["speakers"]
    ]
    outs = [audio(root / p) for p in record["tracks"]]
    return analyze_waveforms(case, record["predicted"], refs, outs)


def analyze_waveforms(case, predicted, refs, outs):
    """用同一组已对齐的参考和导出波形判定整段话轮归属。"""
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
    # 字典序权重：先看归对的话轮数，再看“两轮全对”的说话人数，最后才看帧级支持度喵。
    lengths = np.array([len(owners[r]) for r in roles])[:, None]
    weights = (wins * (len(roles) + 1) + (wins == lengths)) * (len(turns) + 1) + support
    index, output = linear_sum_assignment(-weights)
    mapping = {r: None for r in roles}
    mapping.update({roles[i]: int(j) for i, j in zip(index, output, strict=True)})
    for t in turns:
        t["correct"] = t["owner"] is not None and t["owner"] == mapping[t["role"]]
    complete = sum(all(t["correct"] for t in turns if t["role"] == r) for r in roles)
    # 冲突检查：某个“应当相似/对照”的说话人对如果落到同一条输出轨上，就记为共享轨喵。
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
        "perfect": complete == len(roles) and predicted == case["count"],
    }


def totals(rows):
    """在基础分数字段上叠加话轮归属相关的累计指标喵。"""
    return {**summarize(rows), **turn_totals(rows)}


def turn_totals(rows):
    """只汇总话轮指标，可在没有转写结果时单独使用。"""
    return {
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
    """先跑基础 ASR/分离打分，再逐用例补上话轮归属分析，按条件/人数/语种分组汇总喵。"""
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
