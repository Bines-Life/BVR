"""Transcribe reference WAVs, original mixtures or BVR outputs with identical decoding."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import mlx_whisper
import soundfile as sf

REVISION = "49e6aa286ad60c14352c404340ded53710378a11"


def inputs(root, case, stage):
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
    settings = {
        "model": "mlx-community/whisper-large-v3-mlx",
        "revision": REVISION,
        "mlx_whisper": importlib.metadata.version("mlx-whisper"),
        "language": "per-case",
        "task": "transcribe",
        "temperature": 0.0,
        "condition_on_previous_text": False,
    }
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
            temp = output.with_suffix(".tmp")
            temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + chr(10))
            temp.replace(output)
        print(case["id"], len(result["files"]), flush=True)
