"""工程分轨评测的测试喵，整体分数好看不代表没有偷偷调包。"""

import json

import numpy as np
import pytest
import soundfile as sf

from bvr.cli import main
from bvr.evaluation.stems import evaluate_project_stems


def _project(root, refs, stems):
    """在临时目录里造一个最小工程：master 是参考之和，timeline 里登记每条分轨喵。"""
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
    """整条轨的能量占比看着挺对，但最后四分之一段对调了，也要被抓出来喵。"""
    time = np.arange(16000) / 16000
    a, b = (0.1 * np.sin(2 * np.pi * hz * time) for hz in (220, 440))
    # 两条轨在四个时间窗里的三个都保住了主源，只有最后一个窗互换了。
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
    # 全局能量占比仍是 3:1，靠这个看不出来，得靠分窗检测。
    np.testing.assert_allclose(
        report["reference_energy_share"], [[0.75, 0.25], [0.25, 0.75]]
    )
    assert report["split_references"] == report["mixed_tracks"] == [0, 1]


@pytest.mark.parametrize(
    "case", ["duplicate", "leak", "no_tracks", "silent_reference", "short_file"]
)
def test_project_stems_handles_missing_or_competing_waveforms(tmp_path, case):
    """重复拷贝、渗漏、缺轨、静音参考和长度不符这些坏输入都要按规矩处理喵。"""
    # 最后一个是没填满的短窗口，里面带着真实能量，也必须参与打分。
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
        # 参考全是静音或者文件长度和母带对不上，直接报错拒绝。
        with pytest.raises(ValueError, match="没有可用波形能量|长度与母带不一致"):
            evaluate_project_stems(tmp_path, files)
        return
    report = evaluate_project_stems(tmp_path, files)
    assert report["split_references"] == report["mixed_tracks"] == []
    if case == "duplicate":
        # 同一段被拷贝进两条轨，争议能量全算到第一个参考上。
        assert report["contested_energy_share"] == [1, 0]
        assert report["no_clear_track_references"] == []
    elif case == "leak":
        assert report["whole_track_one_to_one"]
        np.testing.assert_allclose(report["reference_energy_share"], [[0, 1], [1, 0]])
    else:
        # 根本没有分轨时，不存在一一对应，也没有任何参考有明确归属。
        assert not report["whole_track_one_to_one"]
        assert report["reference_energy_share"] == [[], []]
        assert report["no_clear_track_references"] == [0, 1]
