"""直接评测 BVR-Turns 或 BVR-Dialogue-46 分轨工程，无需 ASR。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.bvr_dialogue_46.score import audio
from benchmarks.bvr_turns.evaluate import analyze_waveforms, turn_totals
from bvr.evaluation.separation import si_sdr


def _has_signal(x):
    # 与 si_sdr 的参考能量下限一致。只剔除不能匹配的信号，不要求发声占比。
    y = x.astype(np.float64)
    y -= y.mean()
    return y @ y > 1e-10


def score_case(root, case, *, include_audio_match_slots=False):
    case_id = case["id"]
    source = root / "cases" / case_id
    project = root / "projects" / case_id
    timeline = json.loads((project / "timeline.json").read_text(encoding="utf-8"))
    run = json.loads((project / "run.json").read_text(encoding="utf-8"))
    path = source / "mix.wav"
    mix = audio(path)
    if (
        not np.any(mix)
        or not np.isfinite(mix).all()
        or hashlib.sha256(path.read_bytes()).hexdigest() != run["inputs"]["mix_sha256"]
        or hashlib.sha256(mix.astype("<f4").tobytes()).hexdigest()
        != case["mixture_pcm_sha256"]
    ):
        raise ValueError(f"输入与清单或分轨记录不一致 {case_id}")

    def aligned(path):
        x = audio(path)
        if x.shape != mix.shape or not np.isfinite(x).all():
            raise ValueError(f"长度不一致或存在非有限采样 {path}")
        return x

    refs = [aligned(source / s["reference"]) for s in case["speakers"]]
    if include_audio_match_slots and not all(_has_signal(x) for x in refs):
        raise ValueError(f"参考轨去均值后没有足够能量 {case_id}")
    ref_speech = sum(refs)
    ref_bg = aligned(source / "background.wav")
    if len(refs) != case["count"] or np.max(np.abs(mix - ref_speech - ref_bg)) > 1e-6:
        raise ValueError(f"参考轨无法重建输入 {case_id}")

    # 默认模式只将语音、歌声、背景计入重建，伴奏和事件是平行视图。
    metadata = timeline["metadata"]
    speech, tracks = [], []
    background = np.zeros_like(mix, dtype=np.float64)
    reconstructed = np.zeros_like(mix, dtype=np.float64)
    for track in timeline["tracks"]:
        x = aligned(project / track["file"])
        kind = track["kind"]
        if kind == "master" and np.max(np.abs(mix - x)) > 1e-6:
            raise ValueError(f"导出母带与输入不一致 {case_id}")
        if kind == "speech":
            speech.append(x)
            tracks.append(str((project / track["file"]).relative_to(root)))
        if kind == "background" or (
            kind == "music" and metadata.get("single") == "remix"
        ):
            background += x
        if kind in ("speech", "music_vocals"):
            reconstructed += x

    # 与对白盲测一致。空轨不计入人数，缺失的参考保留 null，不能满足全员达标。
    audible = [i for i, x in enumerate(speech) if np.max(np.abs(x)) > 1e-5]
    predicted = len(audible)
    scores = [None] * len(refs)
    slots = [None] * len(refs)
    if speech:
        matrix = np.array([[si_sdr(y, x) for y in speech] for x in refs])
        rows, cols = linear_sum_assignment(matrix, maximize=True)
        for i, j in zip(rows, cols, strict=True):
            scores[i] = float(matrix[i, j])
        if include_audio_match_slots:
            # 保留原音频分数。字幕归属只在有信号的列中分配，静音轨的
            # 文字一律计作插入。返回过滤前 speech 列的序号。
            valid = [j for j in audible if _has_signal(speech[j])]
            if len(valid) != len(speech):
                rows, cols = linear_sum_assignment(matrix[:, valid], maximize=True)
            for i, j in zip(rows, cols, strict=True):
                slots[i] = valid[j]
    power_ratio = np.mean(background**2) / np.mean(mix.astype(float) ** 2)
    row = {
        k: case[k]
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
    row.update(
        predicted=predicted,
        si_sdr_db=scores,
        all_8db=predicted == len(refs)
        and all(v is not None and v >= 8 for v in scores),
        speech_sum_si_sdr_db=si_sdr(sum(speech, np.zeros_like(mix)), ref_speech),
        background_si_sdr_db=si_sdr(background, ref_bg) if np.any(ref_bg) else None,
        residual_db=float(10 * np.log10(max(power_ratio, 1e-12))),
        reconstruction_error=float(np.max(np.abs(mix - reconstructed - background))),
        tracks=tracks,
        route=metadata["separation_route"],
        identity_review=metadata.get("identity_review"),
        warnings=timeline.get("warnings", []),
        runtime_s=run["runtime_s"],
        commit=run["inputs"]["commit"],
    )
    if include_audio_match_slots:
        row["audio_match_slots"] = slots
    if "turns" in case:
        row.update({k: case[k] for k in ("condition", "family", "sequence")})
        row["assignment"] = analyze_waveforms(case, predicted, refs, speech)
    return row


def summarize(rows):
    sdr = [v for row in rows for v in row["si_sdr_db"] if v is not None]
    bg = [v for row in rows if (v := row["background_si_sdr_db"]) is not None]
    result = {
        "clips": len(rows),
        "speakers": sum(row["count"] for row in rows),
        "predicted": sum(row["predicted"] for row in rows),
        "count_correct": sum(row["predicted"] == row["count"] for row in rows),
        "under": sum(row["predicted"] < row["count"] for row in rows),
        "over": sum(row["predicted"] > row["count"] for row in rows),
        "all_8db": sum(row["all_8db"] for row in rows),
        "median_matched_si_sdr_db": float(np.median(sdr)) if sdr else None,
        "mean_speech_sum_si_sdr_db": float(
            np.mean([r["speech_sum_si_sdr_db"] for r in rows])
        ),
        "mean_background_si_sdr_db": float(np.mean(bg)) if bg else None,
        "mean_residual_db": float(np.mean([r["residual_db"] for r in rows])),
        "max_reconstruction_error": max(r["reconstruction_error"] for r in rows),
        "runtime_s": round(sum(r["runtime_s"] for r in rows), 3),
    }
    if "assignment" in rows[0]:
        result.update(turn_totals(rows))
        result["split_roles"] = sum(len(r["assignment"]["split_roles"]) for r in rows)
    return result


def evaluate(root, *, partial=False):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows, missing = [], []
    for case in manifest["cases"]:
        if partial and not (root / "projects" / case["id"]).is_dir():
            missing.append(case["id"])
        else:
            rows.append(score_case(root, case))
    if not rows:
        raise ValueError("没有可评测的工程")
    axes = ["count", "language", "route"]
    axes.extend(["condition"] if "assignment" in rows[0] else ["timing", "background"])
    groups = {
        axis: {
            str(v): summarize([r for r in rows if r[axis] == v])
            for v in sorted({r[axis] for r in rows})
        }
        for axis in axes
    }
    return {
        "total": summarize(rows),
        "groups": groups,
        "cases": rows,
        "missing": missing,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--partial", action="store_true", help="只跳过尚未生成的工程")
    args = parser.parse_args()
    report = evaluate(args.root, partial=args.partial)
    name = "scores-audio-partial.json" if args.partial else "scores-audio.json"
    (args.root / name).write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(name, report["total"], "missing", len(report["missing"]))
