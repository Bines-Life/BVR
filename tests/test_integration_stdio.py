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
        {"method": "shutdown"},
    ]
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
    assert [i for i, row in enumerate(rows) if not row["ok"]] == [5, 7]
    assert rows[8]["result"] == rows[1]["result"]
    assert rows[0]["result"] == [] and rows[1]["result"][0]["speaker_id"] == "甲"
    stream = rows[2]["result"] + rows[3]["result"]
    assert stream[0]["start_ms"] >= 47 and any(
        r["activity"]["contains_speech"] for r in rows[2:4]
    )
    assert "早上9点至下午5点" in "".join(row["text"] for row in stream)
    assert rows[4]["result"] == json.loads(
        (tmp_path / "新工程/timeline.asr.json").read_text("utf-8")
    )
    assert rows[6]["result"]["tracks"][0]["utterances"]
    assert sidecar.read_bytes() == b"unrelated file"
