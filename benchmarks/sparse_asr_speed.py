"""Read-only ABBA replay of project ASR. Compare complete results, never write subtitles."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

from bvr.asr import Transcriber
from bvr.asr.clip_audio import sparse_windows
from bvr.timeline import TimelineClip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("models", type=Path)
    args = parser.parse_args()
    targets = [
        (
            t["track_id"],
            args.project / t["file"],
            [TimelineClip(c["start_ms"], c["end_ms"]) for c in t["clips"]],
        )
        for t in json.loads((args.project / "timeline.json").read_text())["tracks"]
        if t["kind"] == "speech"
    ]
    asr = Transcriber(models_dir=args.models, auto_download=False, num_threads=2)
    reference = None
    for sparse in (False, True, True, False):
        start = time.perf_counter()
        result = []
        with patch(
            "bvr.asr.service.sparse_windows",
            new=sparse_windows if sparse else lambda *_: None,
        ):
            for track, file, clips in targets:
                result.extend(asr.transcribe(file, track_id=track, clips=clips))
        elapsed = time.perf_counter() - start
        if reference is None:
            reference = result
        assert result == reference, "transcript, boundaries or token timestamps changed"
        print(
            json.dumps(
                {
                    "read": "sparse" if sparse else "full",
                    "seconds": round(elapsed, 3),
                    "tracks": len(targets),
                    "utterances": len(result),
                    "tokens": sum(len(x.tokens) for x in result),
                    "identical": True,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
