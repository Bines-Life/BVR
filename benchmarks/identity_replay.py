"""Read-only replay of the last identity stage on actual exported WAVs; no ASR or separation rerun."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bvr.audio import load_audio
from bvr.config import EngineConfig
from bvr.decomposer.identity_review import review_tracks
from bvr.decomposer.speech_rendering import _stem_metadata
from bvr.decomposer.types import _RenderedTrack
from bvr.embedding import CamPlusEmbedder
from bvr.models import ERES2NET_BASE_MODEL, WESPEAKER_EN_R34_LM_MODEL
from bvr.timeline import RenderMode, TimelineClip, TrackKind


def replay(project, nets):
    tl = json.loads((project / "timeline.json").read_text())
    tracks = []
    for t in tl["tracks"]:
        if t["kind"] != "speech":
            continue
        origins = tuple(
            origin
            for note in t.get("notes") or ()
            if isinstance(note, str) and note.startswith("origin=")
            for origin in note.removeprefix("origin=").split(",")
        )
        _, eligible = _stem_metadata(origins)
        tracks.append(
            _RenderedTrack(
                track_id=t["track_id"],
                kind=TrackKind.SPEECH,
                label=t["label"],
                audio=load_audio(project / t["file"]).samples,
                render_mode=RenderMode(t["render_mode"]),
                clips=tuple(
                    TimelineClip(c["start_ms"], c["end_ms"]) for c in t["clips"]
                ),
                speaker_id=t.get("speaker_id"),
                identity_review_eligible=eligible,
            )
        )
    out, events = review_tracks(tracks, 16000, nets, tl["metadata"]["max_speakers"])
    delta = sum((t.audio.astype(np.float64) for t in out), 0.0) - sum(
        (t.audio.astype(np.float64) for t in tracks), 0.0
    )
    return {
        "before": len(tracks),
        "after": len(out),
        "changes": events,
        "max_abs_speech_sum_delta": float(np.max(np.abs(delta))),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("projects", nargs="+", type=Path)
    args = p.parse_args()
    nets = [
        CamPlusEmbedder(args.models / m.filename, EngineConfig(num_threads=2)).embed
        for m in (ERES2NET_BASE_MODEL, WESPEAKER_EN_R34_LM_MODEL)
    ]
    for project in args.projects:
        print(
            json.dumps(
                {"project": project.name, **replay(project, nets)}, ensure_ascii=False
            ),
            flush=True,
        )
