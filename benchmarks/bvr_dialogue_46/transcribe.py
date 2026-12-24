"""用完全一致的解码设置转写参考 WAV、原始混音或 BVR 输出喵，设置变了旧结果就不认了。"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import mlx_whisper
import soundfile as sf

# 固定 Whisper 模型仓库的提交号，避免上游悄悄更新导致前后结果不可比喵。
REVISION = "49e6aa286ad60c14352c404340ded53710378a11"


def inputs(root, case, stage):
    """按阶段列出要转写的文件：sources 是混音加参考轨，outputs 是工程 timeline 里的语音轨喵。"""
    folder = root / "cases" / case["id"]
    if stage == "sources":
        names = ["mix.wav"] + [speaker["reference"] for speaker in case["speakers"]]
        return [folder / name for name in names]
    project = root / "projects" / case["id"]
    tracks = json.loads((project / "timeline.json").read_text())["tracks"]
    return [project / t["file"] for t in tracks if t["kind"] == "speech"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("stage", choices=["sources", "outputs"])
    args = parser.parse_args()
    output = args.root / f"asr-{args.stage}.json"
    # 这一整份 settings 会写进结果文件，并在下次运行时逐字比对，保证 ASR 条件一致喵。
    settings = {
        "model": "mlx-community/whisper-large-v3-mlx",
        "revision": REVISION,
        "mlx_whisper": importlib.metadata.version("mlx-whisper"),
        "language": "per-case",
        "task": "transcribe",
        "temperature": 0.0,
        "condition_on_previous_text": False,
    }
    # 支持断点续跑：已有结果文件且设置一致就接着写，否则视为设置变更。
    result = (
        json.loads(output.read_text())
        if output.is_file()
        else {"settings": settings, "files": {}}
    )
    if result["settings"] != settings:
        raise ValueError("ASR settings changed. Choose a fresh result file.")
    for case in json.loads((args.root / "manifest.json").read_text())["cases"]:
        for filename in inputs(args.root, case, args.stage):
            key = filename.relative_to(args.root).as_posix()
            digest = hashlib.sha256(filename.read_bytes()).hexdigest()
            old = result["files"].get(key, {})
            # 文件内容哈希和语种都没变就跳过，省得反复跑 Whisper。
            if old.get("sha256") == digest and old.get("lang") == case["language"]:
                continue
            x, rate = sf.read(filename, dtype="float32")
            if rate != 16000 or x.ndim != 1:
                raise ValueError(f"expected 16 kHz mono: {filename}")
            rec = mlx_whisper.transcribe(
                x,
                path_or_hf_repo=str(args.weights.resolve()),
                language=case["language"],
                task="transcribe",
                temperature=0.0,
                condition_on_previous_text=False,
                verbose=None,
            )
            result["files"][key] = {
                "text": rec["text"].strip(),
                "sha256": digest,
                "lang": case["language"],
            }
            # 每写完一条就经临时文件原子替换，进程被中断也不丢已转好的部分喵。
            temp = output.with_suffix(".tmp")
            temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + chr(10))
            temp.replace(output)
        print(case["id"], len(result["files"]), flush=True)
