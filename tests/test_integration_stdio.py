"""在独立目录构建和离线安装 wheel，再从宿主进程发送真实请求。"""

import base64
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import soundfile as sf

from bvr.models import MODEL_ASSETS, default_models_dir, file_sha256


def _review_project(folder, wav):
    """整段语音只留在背景中，字幕文件故意不可解析。"""
    folder.mkdir()
    info = sf.info(wav)
    clock = {
        "duration_ms": round(info.frames / info.samplerate * 1000),
        "sample_rate": info.samplerate,
        "channels": info.channels,
    }
    tracks = []
    for key, kind, mode in (
        ("原音", "master", "original_master"),
        ("底轨", "background", "residual_mix"),
    ):
        name = f"{key}.wav"
        shutil.copyfile(wav, folder / name)
        tracks.append(
            dict(clock, track_id=key, kind=kind, render_mode=mode, file=name, clips=[])
        )
    doc = dict(
        clock, schema_version="bvr.timeline.v1", master_file="原音.wav", tracks=tracks
    )
    (folder / "timeline.json").write_text(json.dumps(doc), encoding="utf-8")
    (folder / "timeline.asr.json").write_bytes(b"unrelated file")


@pytest.mark.integration
def test_stdio_installed_wheel(tmp_path):
    if os.getenv("BVR_RUN_INTEGRATION") != "1" or not os.getenv("BVR_ASR_TEST_WAV"):
        pytest.skip("requires decomposition models and the local pinned ASR fixture")
    wav = Path(os.environ["BVR_ASR_TEST_WAV"]).resolve()
    assert (
        file_sha256(wav)
        == "b77f1794fe374a0ba1ee1dc458bfaf9349496cbbfc32780c50ba3c5a7ad8e373"
    )
    repo = Path(__file__).resolve().parents[1]
    build, site, cache = (tmp_path / name for name in ("build", "site", "models"))
    shutil.copytree(repo / "src" / "bvr", build / "src" / "bvr")
    for filename in ("pyproject.toml", "LICENSE", "NOTICE", "README.md"):
        shutil.copyfile(repo / filename, build / filename)
    env = {**os.environ, "PYTHONPATH": "", "PYTHONNOUSERSITE": "1"}
    if importlib.util.find_spec("setuptools") is None and shutil.which("uv"):
        builder = ["uv", "build", "--wheel", "--offline"]
    else:
        builder = [
            sys.executable,
            "-c",
            'from setuptools.build_meta import build_wheel;build_wheel("dist")',
        ]
    subprocess.run(
        builder,
        cwd=build,
        env=env,
        check=True,
        capture_output=True,
        timeout=90,
    )
    (wheel,) = (build / "dist").glob("*.whl")
    installer = (
        ["uv", "pip", "install", "--offline"]
        if shutil.which("uv")
        else [sys.executable, "-m", "pip", "install", "--no-index"]
    )
    subprocess.run(
        [*installer, "--target", site, "--no-deps", wheel],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        timeout=90,
    )
    env.update(PYTHONPATH=str(site), PYTHONIOENCODING="ascii")
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import bvr.examples.stdio as s, os; from pathlib import Path; "
                "assert Path(s.__file__).is_relative_to(os.environ['PYTHONPATH'])"
            ),
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        timeout=60,
    )
    root = default_models_dir().resolve()
    for asset in MODEL_ASSETS:
        src = root / asset.filename
        if asset.key.startswith("sepformer_") or not src.is_file():
            continue
        dst = cache / asset.filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            dst.symlink_to(src)
        except OSError:
            pytest.skip("model links unavailable")
    project = tmp_path / "existing"
    project.mkdir()
    shutil.copyfile(wav, project / "audio.wav")
    doc = {
        "schema_version": "bvr.timeline.v1",
        "tracks": [{"track_id": "a", "kind": "speech", "file": "audio.wav"}],
    }
    (project / "timeline.json").write_text(json.dumps(doc), encoding="utf-8")
    sidecar = project / "timeline.asr.json"
    sidecar.write_bytes(b"unrelated file")
    residual = tmp_path / "待复核"
    _review_project(residual, wav)

    def snapshot():
        return {
            p.name: (p.stat().st_mtime_ns, file_sha256(p)) for p in residual.iterdir()
        }

    before = snapshot()
    samples, rate = sf.read(wav, dtype="int16")
    assert rate == 16000
    requests = [
        {"method": "stream_open", "stream_id": 2, "offset_ms": 47},
        {"method": "transcribe", "audio": str(wav), "speaker_id": "甲"},
        {
            "method": "stream_accept",
            "stream_id": 2,
            "pcm": base64.b64encode(samples.astype("<i2").tobytes()).decode(),
        },
        {"method": "stream_flush", "stream_id": 2},
        {
            "method": "process",
            "audio": base64.b64encode(wav.read_bytes()).decode(),
            "encoding": "base64",
            "output_dir": "新工程",
        },
        {"method": "process", "audio": str(wav), "output_dir": "新工程"},
        {"method": "transcribe_project", "project": "existing"},
        {"method": "transcribe", "audio": str(wav) + "/.", "reduce_echo": True},
        {"method": "transcribe", "audio": str(wav), "speaker_id": "甲"},
    ]
    review = {"method": "review_uncovered_speech", "project": residual.name}
    extra_requests = [
        requests[0],
        {**requests[0], "stream_id": "2"},
        requests[2],
        {**requests[2], "stream_id": "2"},
        review,
        {**review, "project": "待复核/timeline.asr.json"},
        {**review, "project": "待复核/timeline.json"},
        requests[3],
        {**requests[3], "stream_id": "2"},
        {**review, "project": "新工程"},
        {
            "method": "transcribe_confirmed_speech",
            "confirmed_speech": True,
            "sample_rate": 16000,
            "channels": 1,
            "offset_ms": 2000,
            "pcm": base64.b64encode(
                samples[32000:52800].astype("<i2").tobytes()
            ).decode(),
        },
        {"method": "shutdown"},
    ]
    requests.extend(extra_requests)
    data = "".join(
        json.dumps({"id": i, **q}, ensure_ascii=False) + "\n"
        for i, q in enumerate(requests)
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "bvr.examples.stdio",
            "--language",
            "zh",
            "--models-dir",
            cache,
            "--min-speaker-track-seconds",
            "0.30",
        ],
        cwd=tmp_path,
        env=env,
        input=data.encode(),
        capture_output=True,
        check=True,
        timeout=180,
    )
    rows = [json.loads(line) for line in completed.stdout.splitlines()]
    assert [r["id"] for r in rows] == list(range(len(requests)))
    extra = rows[-len(extra_requests) :]
    assert [i for i, row in enumerate(rows[: -len(extra)]) if not row["ok"]] == [5, 7]
    assert [i for i, row in enumerate(extra) if not row["ok"]] == [5]
    assert "待复核" not in extra[5]["error"]
    assert extra[4]["result"] == extra[6]["result"]
    assert extra[9]["result"] == []
    short = extra[10]["result"]
    assert short["candidate_only"] and short["samples"] == 20800
    (sentence,) = short["utterances"]
    assert sentence["start_ms"] == 2000 and sentence["end_ms"] == 3300
    assert "早上9点" in sentence["text"] and sentence["tokens"]
    assert all(2000 <= t["time_ms"] <= 3300 for t in sentence["tokens"])
    candidates = extra[4]["result"]
    assert candidates and all(
        u["track_id"] == "底轨" and u["speaker_id"] is None and u["tokens"]
        for u in candidates
    )
    phrase = "早上9点至下午5点"
    assert phrase in "".join(u["text"] for u in candidates)
    for i, reference in ((2, 2), (3, 2), (7, 3), (8, 3)):
        assert extra[i] == {**rows[reference], "id": extra[i]["id"]}
    assert snapshot() == before
    assert rows[8]["result"] == rows[1]["result"]
    assert rows[0]["result"] == [] and rows[1]["result"][0]["speaker_id"] == "甲"
    stream = rows[2]["result"] + rows[3]["result"]
    assert stream[0]["start_ms"] >= 47 and any(
        r["activity"]["contains_speech"] for r in rows[2:4]
    )
    assert phrase in "".join(row["text"] for row in stream)
    assert rows[4]["result"] == json.loads(
        (tmp_path / "新工程/timeline.asr.json").read_text("utf-8")
    )
    assert rows[6]["result"]["tracks"][0]["utterances"]
    assert sidecar.read_bytes() == b"unrelated file"
