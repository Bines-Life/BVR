"""Offline wall-clock comparison. Run each revision separately, with the same file, models and threads."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from bvr import Decomposer, DecompositionConfig


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    config = {
        "single": "remix",
        "auto_download": False,
        "num_threads": args.threads,
        "identity_review": "on",
    }
    if args.device != "cpu":
        config["separator_device"] = args.device
    events = []
    start = time.perf_counter()

    def progress(ev):
        events.append((time.perf_counter() - start, ev.stage, ev.detail))

    engine = Decomposer(
        DecompositionConfig(**config), models_dir=args.models, progress=progress
    )
    ready = time.perf_counter()
    p = engine.decompose(args.audio, args.output / "project")
    end = time.perf_counter()
    stages = {}
    for (t, stage, _), (t2, _, _) in zip(
        events, [*events[1:], (end - start, "", "")], strict=True
    ):
        stages[stage] = stages.get(stage, 0.0) + t2 - t
    row = {
        "init_s": ready - start,
        "decompose_s": end - ready,
        "wall_s": end - start,
        "stages_s": stages,
        "duration_s": p.duration_ms / 1000,
        "route": p.metadata.get("separation_route"),
        "ids": [t.track_id for t in p.tracks],
        "identity_review": p.metadata.get("identity_review"),
        "threads": args.threads,
        "separator_device": args.device,
        "events": events,
    }
    (args.output / "timings.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2)
    )
    print(
        json.dumps({k: v for k, v in row.items() if k != "events"}, ensure_ascii=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
