"""只读复跑 BVR-Turns 或 BVR-Dialogue-46 的工程 ASR 与独立参考轨 ASR。"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

import bvr
from benchmarks.bvr_dialogue_46.score import audio as waveform
from benchmarks.bvr_dialogue_46.separate import output_hashes
from benchmarks.bvr_turns.score_audio import score_case, summarize
from bvr.asr import Transcriber
from bvr.asr.project_io import read_json
from bvr.evaluation import transcript_metrics, transcript_tracks

_COUNTS = (
    "reference_units",
    "hypothesis_units",
    "substitutions",
    "deletions",
    "insertions",
    "errors",
)


def _file(directory, name):
    if (
        not isinstance(name, str)
        or not name
        or Path(name).is_absolute()
        or ".." in Path(name).parts
    ):
        raise ValueError("基准文件需要相对路径")
    path = directory / name
    if not path.is_file() or not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"基准文件缺失或越界 {name}")
    return path


def _checkout():
    # 分轨可能来自另一提交。仅在本地源码检出时记录正在执行的 BVR 版本。
    repo = Path(bvr.__file__).resolve().parents[2]
    if (
        not (repo / ".git").exists()
        or (repo / "src/bvr").resolve() != Path(bvr.__file__).resolve().parent
    ):
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _turns(case, paths):
    """BVR-Turns 每个角色恰有两个互不重叠的发言，不能靠空集合判为全对。"""
    roles = {s["role"]: s for s in case["speakers"]}
    rows = case["turns"]
    if (
        case["timing"] != "turns"
        or len(roles) != case["count"]
        or not rows
        or case["sequence"] != "".join(t["role"] for t in rows)
        or not case["pairs"]
        or any(
            len(set(p["roles"])) != 2
            or len(p["roles"]) != 2
            or not set(p["roles"]) <= roles.keys()
            for p in case["pairs"]
        )
    ):
        raise ValueError("话轮或角色序列无效")
    length = sf.info(next(iter(paths.values()))).frames
    last = 0
    for turn in rows:
        start, end = turn["start"], turn["end"]
        role = turn["role"]
        if (
            type(start) is not int
            or type(end) is not int
            or not last <= start < end <= length
            or role not in roles
            or turn["speaker"] != roles[role]["speaker"]
            or not turn["text"].strip()
        ):
            raise ValueError("话轮区间或说话人无效")
        last = end
    for role, speaker in roles.items():
        parts = [t for t in rows if t["role"] == role]
        if len(parts) != 2 or " ".join(t["text"] for t in parts) != speaker["text"]:
            raise ValueError("话轮数量或文字与参考不一致")
        voice = waveform(paths[speaker["speaker"]])
        for t in parts:
            segment = voice[t["start"] : t["end"]]
            if not np.any(segment):
                raise ValueError("参考话轮为空")
            segment[:] = 0
        if np.any(voice):
            raise ValueError("参考声音落在话轮区间外")


def _inputs(root, case, seen):
    key = case["id"]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", key) or key.casefold() in seen:
        raise ValueError("无效或重复的样本 ID")
    seen.add(key.casefold())
    source, project = (root / name / key for name in ("cases", "projects"))
    for folder in (source, project):
        if (
            not folder.is_dir()
            or folder.is_symlink()
            or folder.resolve().parent != folder.parent.resolve()
        ):
            raise ValueError(f"样本目录缺失或越界 {key}")
    if case["language"] not in ("zh", "en") or case["timing"] not in (
        "solo",
        "turns",
        "staggered",
        "simultaneous",
        "quiet_overlap",
    ):
        raise ValueError(f"未知的语种或混音方式 {key}")
    refs, paths = {}, {}
    originals = [_file(source, name) for name in ("mix.wav", "background.wav")]
    for speaker in case["speakers"]:
        name, text = speaker["speaker"], speaker["text"]
        if name in refs or not transcript_metrics({name: text}, {}).reference_units:
            raise ValueError(f"重复说话人或没有可计分的参考文本 {key}")
        refs[name] = text
        path = _file(source, speaker["reference"])
        if any(path.samefile(other) for other in (*originals, *paths.values())):
            raise ValueError(f"重复使用了其他输入作为参考轨 {key}")
        paths[name] = path
    if not refs or len(refs) != case["count"] or type(case["count"]) is not int:
        raise ValueError(f"参考说话人与参考轨数量不一致 {key}")

    record = read_json(_file(project, "run.json"))
    run = record["inputs"]
    if (
        not re.fullmatch("[0-9a-f]{40}", run["commit"])
        or run["speaker_count"] != "blind"
        or run["speaker_gallery"] is not None
        or type(run["threads"]) is not int
        or run["threads"] < 1
        or not run["models"]
    ):
        raise ValueError(f"缺少盲分轨记录 {key}")
    settings = {k: v for k, v in run.items() if k != "mix_sha256"}
    timeline = read_json(_file(project, "timeline.json"))
    tracks = timeline["tracks"]
    meta = timeline["metadata"]
    if (
        meta["speaker_count_estimated"] is not True
        or meta["speaker_count_mode"] != "adaptive"
        or meta["blind_speaker_separation_enabled"] is not True
        or meta["gallery_guided_requested"] is not False
        or meta["gallery_recursive_separation"] is not False
        or meta["gallery_local_reference"] is not False
        or meta["gallery_model"] is not None
    ):
        raise ValueError(f"实际分轨工程使用了非盲配置 {key}")
    kinds = [t["kind"] for t in tracks]
    master = next((t["file"] for t in tracks if t["kind"] == "master"), None)
    if (
        type(timeline["duration_ms"]) is not int
        or timeline["sample_rate"] != 16000
        or timeline["channels"] != 1
        or kinds.count("master") != 1
        or master != timeline["master_file"]
        or kinds.count("background") != 1
        or timeline["metadata"]["single"] != "all"
        or timeline["metadata"]["speakers_extracted"] != kinds.count("speech")
        or timeline["duration_ms"] != round(sf.info(_file(project, master)).frames / 16)
    ):
        raise ValueError(f"工程缺少母带、背景或对白轨，或时长不符 {key}")
    for track in tracks:
        path = _file(project, track["file"])
        if track["duration_ms"] != timeline["duration_ms"] or any(
            path.samefile(p) for p in paths.values()
        ):
            raise ValueError(f"工程音轨错位或引用了参考文件 {key}")
    verified = "outputs" in record
    if verified and record["outputs"] != output_hashes(project):
        raise ValueError(f"分轨清单或音轨已改动 {key}")
    return project, timeline, settings, paths, refs, verified


def _check_times(utterances, duration):
    last = 0
    for u in utterances:
        start, end = u["start_ms"], u["end_ms"]
        if (
            type(start) is not int
            or type(end) is not int
            or not last <= start < end <= duration
        ):
            raise ValueError("字幕错序、重叠或越过母带边界")
        last = start
        for token in u["tokens"]:
            time = token["time_ms"]
            if type(time) is not int or not last <= time <= end:
                raise ValueError("token 时间戳错序或越过字幕边界")
            last = time
        last = end


def _tracks(timeline, result):
    tracks = transcript_tracks(result)
    expected = {t["track_id"] for t in timeline["tracks"] if t["kind"] == "speech"}
    if set(tracks) != expected or result["duration_ms"] != timeline["duration_ms"]:
        raise ValueError("转写结果改变了工程时长或语音轨集合")
    for t in result["tracks"]:
        if t["kind"] == "speech":
            _check_times(t["utterances"], timeline["duration_ms"])
    return tracks


def _score(refs, hyps, *, assignment=None):
    result = transcript_metrics(refs, hyps, unit="mixed", assignment=assignment)
    return {k: getattr(result, k) for k in (*_COUNTS, "error_rate")}


def _summary(rows):
    result = {
        "clips": len(rows),
        "empty_speech_tracks": sum(r["empty_speech_tracks"] for r in rows),
    }
    for key in ("project", "clean", "project_audio_aligned", "clean_by_speaker"):
        counts = {field: sum(r[key][field] for r in rows) for field in _COUNTS}
        counts["error_rate"] = counts["errors"] / counts["reference_units"]
        result[key] = counts
    return result


def evaluate(
    root: Path,
    models: Path,
    *,
    threads: int = 2,
    itn: bool = False,
    allow_legacy: bool = False,
):
    """仅从分轨工程读取预测。后续干声实验不把参考人数、文本或时间段传给工程转写。"""
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    if not manifest["cases"] or manifest["sample_rate"] != 16000 or threads < 1:
        raise ValueError("需要非空的 16 kHz 基准清单和正线程数")
    seen: set[str] = set()
    jobs = []
    audio: list[dict] = []
    settings = checked = None
    for case in manifest["cases"]:
        project, timeline, run, paths, refs, verified = _inputs(root, case, seen)
        if not verified and not allow_legacy:
            raise ValueError(
                "旧分轨工程缺少输出校验值。请重新分轨，或明确使用 --allow-legacy"
            )
        if checked is not None and checked != verified:
            raise ValueError("不能混用已校验和未校验的分轨工程")
        checked = verified
        if (
            "calibration_models" in manifest
            or "sequence" in case
            or "turns" in case
            or any("role" in s for s in case["speakers"])
        ):
            _turns(case, paths)
        if settings is not None and settings != run:
            raise ValueError("不能混用不同提交或配置的分轨工程")
        settings = run
        # 复用音频基准的混音双哈希、参考重建、采样率和输出对齐校验。
        row = score_case(root, case, include_audio_match_slots=True)
        if audio and ("assignment" in row) != ("assignment" in audio[0]):
            raise ValueError("不能混用两种基准的清单")
        # 音频矩阵的列按原时间线的对白轨排列，不能按 ASR 返回顺序解释。
        speech = [t["track_id"] for t in timeline["tracks"] if t["kind"] == "speech"]
        assignment = {
            name: speech[j]
            for name, j in zip(refs, row["audio_match_slots"], strict=True)
            if j is not None
        }
        audio.append(row)
        jobs.append((project, timeline, paths, refs, assignment))
    engine = Transcriber(
        models_dir=models,
        auto_download=False,
        use_itn=itn,
        num_threads=threads,
        language="auto",
    )
    rows, info = [], None
    for (project, timeline, paths, refs, assignment), row in zip(
        jobs, audio, strict=True
    ):
        result = engine.transcribe_project(project, write=False)
        tracks = _tracks(timeline, result)
        metadata = result["metadata"]["asr"]
        current = {
            k: metadata[k]
            for k in ("model", "revision", "runtime", "language", "use_itn")
        }
        if (
            current["use_itn"] is not itn
            or current["language"] != "auto"
            or (info and current != info)
        ):
            raise ValueError("ASR 参数或模型不一致")
        info = current
        clean = {}
        for name, path in paths.items():
            utterances = [u.to_dict() for u in engine.transcribe(path)]
            _check_times(utterances, timeline["duration_ms"])
            clean[name] = " ".join(u["text"] for u in utterances)
        delta = row["predicted"] - row["count"]
        rows.append(
            {
                **{
                    k: row[k]
                    for k in (
                        "id",
                        "language",
                        "timing",
                        "count",
                        "predicted",
                        "audio_match_slots",
                        "all_8db",
                        "reconstruction_error",
                    )
                },
                "count_status": "correct"
                if not delta
                else ("under" if delta < 0 else "over"),
                "speech_tracks": len(tracks),
                "empty_speech_tracks": sum(
                    not text.strip() for text in tracks.values()
                ),
                "project": _score(refs, tracks),
                "clean": _score(refs, clean),
                "project_audio_aligned": _score(refs, tracks, assignment=assignment),
                "clean_by_speaker": _score(
                    refs, clean, assignment={name: name for name in refs}
                ),
            }
        )
    assert settings is not None and info is not None  # 已验证非空清单和每个工程
    return {
        "schema_version": "bvr.project-asr.v1",
        "unit": "mixed",
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "outputs_verified": checked,
        "separation_commit": settings["commit"],
        "separation_threads": settings["threads"],
        "asr": {**info, "threads": threads, "checkout": _checkout()},
        "audio": summarize(audio),
        "total": _summary(rows),
        "groups": {
            axis: {
                v: _summary([r for r in rows if r[axis] == v])
                for v in sorted({r[axis] for r in rows})
            }
            for axis in ("language", "timing", "count_status")
        },
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--itn", action="store_true", help="开启逆文本正则化，默认按原文计分"
    )
    parser.add_argument(
        "--allow-legacy",
        action="store_true",
        help="接受没有输出校验值的旧工程，不能绕过校验失败",
    )
    args = parser.parse_args()
    report = evaluate(
        args.root,
        args.models,
        threads=args.threads,
        itn=args.itn,
        allow_legacy=args.allow_legacy,
    )
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
