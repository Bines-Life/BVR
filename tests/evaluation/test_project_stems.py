import json

import numpy as np
import pytest
import soundfile as sf

from bvr.cli import main
from bvr.evaluation.stems import evaluate_project_stems


def _project(root, refs, stems):
    sf.write(root / "master.wav", sum(refs), 16000, subtype="FLOAT")
    files = []
    tracks = [{"kind": "background", "file": "master.wav"}]
    for i, ref in enumerate(refs):
        path = root / f"r{i}.wav"
        sf.write(path, ref, 16000, subtype="FLOAT")
        files.append(path)
    for i, stem in enumerate(stems):
        name = f"s{i}.wav"
        sf.write(root / name, stem, 16000, subtype="FLOAT")
        tracks.append({"kind": "speech", "file": name})
    (root / "timeline.json").write_text(json.dumps({"tracks": tracks}))
    return files


def test_project_stems_locates_swaps_despite_good_whole_track_scores(tmp_path):
    time = np.arange(16000) / 16000
    a, b = (0.1 * np.sin(2 * np.pi * hz * time) for hz in (220, 440))
    # Both tracks keep their principal source for three of the four windows.
    stems = [np.where(time < 0.75, a, b), np.where(time < 0.75, b, a)]
    files = _project(tmp_path, [a, b], stems)
    output = tmp_path / "report.json"
    assert (
        main(
            [
                "evaluate",
                "stems",
                str(tmp_path),
                "--references",
                *map(str, files),
                "--out",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_text())
    assert report["whole_track_one_to_one"]
    np.testing.assert_allclose(
        report["reference_energy_share"], [[0.75, 0.25], [0.25, 0.75]]
    )
    assert report["split_references"] == report["mixed_tracks"] == [0, 1]


@pytest.mark.parametrize(
    "case", ["duplicate", "leak", "no_tracks", "silent_reference", "short_file"]
)
def test_project_stems_handles_missing_or_competing_waveforms(tmp_path, case):
    # An incomplete final window carries real energy and must be scored.
    t = np.arange(5800) / 16000
    a = 0.1 * np.sin(2 * np.pi * 320 * t)
    b = 0.1 * np.sin(2 * np.pi * 640 * t)
    refs = [a, np.zeros_like(b) if case == "silent_reference" else b]
    stems = {
        "duplicate": [a, a, b],
        "leak": [b + 0.001 * a, a],
        "no_tracks": [],
        "silent_reference": [a],
        "short_file": [a[:-2]],
    }[case]
    files = _project(tmp_path, refs, stems)
    if case in ("silent_reference", "short_file"):
        with pytest.raises(ValueError, match="没有可用波形能量|长度与母带不一致"):
            evaluate_project_stems(tmp_path, files)
        return
    report = evaluate_project_stems(tmp_path, files)
    assert report["split_references"] == report["mixed_tracks"] == []
    if case == "duplicate":
        assert report["contested_energy_share"] == [1, 0]
        assert report["no_clear_track_references"] == []
    elif case == "leak":
        assert report["whole_track_one_to_one"]
        np.testing.assert_allclose(report["reference_energy_share"], [[0, 1], [1, 0]])
    else:
        assert not report["whole_track_one_to_one"]
        assert report["reference_energy_share"] == [[], []]
        assert report["no_clear_track_references"] == [0, 1]
