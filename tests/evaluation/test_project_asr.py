"""用真实 WAV 和可控的离线识别器验证工程评测协议。"""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import soundfile as sf


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _utterance(text):
    return {
        "track_id": "voice",
        "start_ms": 1,
        "end_ms": 99,
        "text": text,
        "tokens": [{"time_ms": 10}, {"time_ms": 70}],
    }


def _case(root, key, text):
    source, project = (root / folder / key for folder in ("cases", "projects"))
    source.mkdir(parents=True)
    project.mkdir(parents=True)
    x = np.random.default_rng(ord(key)).normal(0, 0.05, 1600).astype("<f4")
    for folder in (source, project):
        sf.write(folder / "background.wav", np.zeros_like(x), 16000, subtype="FLOAT")
    for path in (
        source / "mix.wav",
        source / "ref-1.wav",
        project / "master.wav",
        project / "voice.wav",
    ):
        sf.write(path, x, 16000, subtype="FLOAT")

    _write(
        project / "timeline.json",
        {
            "schema_version": "bvr.timeline.v1",
            "metadata": {
                "single": "all",
                "speakers_extracted": 1,
                "separation_route": "test",
            },
            "sample_rate": 16000,
            "channels": 1,
            "duration_ms": 100,
            "master_file": "master.wav",
            "tracks": [
                {
                    "kind": kind,
                    "track_id": name,
                    "file": name + ".wav",
                    "duration_ms": 100,
                }
                for kind, name in (
                    ("master", "master"),
                    ("speech", "voice"),
                    ("background", "background"),
                )
            ],
        },
    )
    (project / "timeline.asr.json").write_bytes(b"stale")
    _write(
        project / "run.json",
        {
            "runtime_s": 0.01,
            "inputs": {
                "threads": 2,
                "speaker_count": "blind",
                "speaker_gallery": None,
                "commit": "f" * 40,
                "models": str(root / "private_models"),
                "mix_sha256": hashlib.sha256(
                    (source / "mix.wav").read_bytes()
                ).hexdigest(),
            },
        },
    )
    return {
        "id": key,
        "count": 1,
        "duration_s": 0.1,
        "language": "zh",
        "timing": "solo",
        "background": "none",
        "snr_db": None,
        "mixture_pcm_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        "speakers": [
            {"speaker": "private_name", "reference": "ref-1.wav", "text": text}
        ],
    }


@pytest.fixture
def bench(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks import project_asr

    texts = {"A": "明", "B": "山河万里天地日月星"}
    _write(
        tmp_path / "manifest.json",
        {
            "sample_rate": 16000,
            "cases": [_case(tmp_path, k, v) for k, v in texts.items()],
        },
    )

    class Engine:
        calls: ClassVar[list[tuple[str, str]]] = []
        problem = None

        def __init__(
            self, *, models_dir, auto_download, use_itn, num_threads, language
        ):
            assert models_dir == tmp_path / "private_models" and auto_download is False
            assert num_threads == 2 and language == "auto"
            self.meta = {
                "model": "local",
                "revision": "1",
                "runtime": "offline",
                "language": language,
                "use_itn": use_itn,
            }

        def transcribe_project(self, project, *, write):
            assert write is False and project.parent == tmp_path / "projects"
            self.calls.append(("project", project.name))
            result = _read(project / "timeline.json")
            result["metadata"]["asr"] = self.meta
            for t in result["tracks"]:
                if t["kind"] == "speech":
                    t["utterances"] = [
                        _utterance("月" if project.name == "A" else texts["B"])
                    ]
            if self.problem:
                type(self).problem(result)
            return result

        def transcribe(self, path):
            assert path.name == "ref-1.wav" and path.parent.parent == tmp_path / "cases"
            self.calls.append(("clean", path.parent.name))
            return [
                SimpleNamespace(to_dict=lambda: _utterance(texts[path.parent.name]))
            ]

    monkeypatch.setattr(project_asr, "Transcriber", Engine)

    def run(itn=False):
        return project_asr.evaluate(tmp_path, tmp_path / "private_models", itn=itn)

    return run, Engine


@pytest.mark.parametrize("itn", [True, False])
def test_micro_average_no_writes_or_content_in_report(bench, tmp_path, itn):
    run, engine = bench

    def state():
        return {
            p: (p.stat().st_mtime_ns, p.read_bytes())
            for p in tmp_path.rglob("*")
            if p.is_file()
        }

    before = state()
    report = run(itn)
    assert state() == before
    assert engine.calls == [
        ("project", "A"),
        ("clean", "A"),
        ("project", "B"),
        ("clean", "B"),
    ]
    assert report["asr"]["use_itn"] is itn
    assert report["audio"]["count_correct"] == report["audio"]["all_8db"] == 2
    total = report["total"]
    assert total["project"]["error_rate"] == 0.1
    assert total["project"]["substitutions"] == 1
    assert total["clean"]["error_rate"] == 0
    assert report["groups"]["language"]["zh"] == total
    assert report["groups"]["count_status"]["correct"] == total
    encoded = json.dumps(report, allow_nan=False, ensure_ascii=False)
    for value in ("private_models", "private_name", "山河", "明", "月", str(tmp_path)):
        assert value not in encoded


def test_missing_and_empty_speech_both_count_as_deletions(bench, tmp_path):
    run, engine = bench
    p = tmp_path / "projects" / "A"
    timeline = _read(p / "timeline.json")
    timeline["tracks"].pop(1)
    timeline["metadata"]["speakers_extracted"] = 0
    _write(p / "timeline.json", timeline)
    (p / "background.wav").write_bytes((p / "master.wav").read_bytes())

    def clear(result):
        for t in result["tracks"]:
            if t["kind"] == "speech":
                t["utterances"] = []

    engine.problem = clear
    d = run()
    assert d["total"]["empty_speech_tracks"] == 1
    assert d["total"]["project"]["deletions"] == 10
    assert d["groups"]["count_status"]["under"]["project"]["deletions"] == 1
    assert d["audio"]["under"] == 1


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "traversal",
        "missing_project",
        "hash",
        "blank_ref",
        "duplicate_speaker",
        "ref_escape",
        "track_escape",
        "track_alias",
        "missing_track",
        "no_master",
        "length",
        "commit",
        "threads",
        "known_speakers",
        "unreadable",
    ],
)
def test_invalid_or_mixed_inputs_fail_before_decoding(tmp_path, bench, change):
    run, engine = bench
    manifest = tmp_path / "manifest.json"
    payload = _read(manifest)
    case = payload["cases"][-1]
    p = tmp_path / "projects" / "B"
    t = _read(p / "timeline.json")
    settings = _read(p / "run.json")
    match change:
        case "duplicate":
            case["id"] = "A"
        case "traversal":
            case["id"] = "../other"
        case "missing_project":
            case["id"] = "X"
        case "hash":
            case["mixture_pcm_sha256"] = "0" * 64
        case "blank_ref":
            case["speakers"][0]["text"] = "..."
        case "duplicate_speaker":
            case["speakers"] *= 2
        case "ref_escape":
            case["speakers"][0]["reference"] = "../A/ref-1.wav"
        case "track_escape":
            t["tracks"][1]["file"] = "../A/voice.wav"
        case "track_alias":
            (p / "voice.wav").unlink()
            (p / "voice.wav").hardlink_to(tmp_path / "cases" / "B" / "ref-1.wav")
        case "missing_track":
            t["tracks"].pop(1)
        case "no_master":
            t["tracks"].pop(0)
        case "length":
            t["duration_ms"] = 101
        case "commit":
            settings["inputs"]["commit"] = "e" * 40
        case "threads":
            settings["inputs"]["threads"] = 8
        case "known_speakers":
            settings["inputs"]["speaker_count"] = 1
        case "unreadable":
            (p / "voice.wav").unlink()
    _write(manifest, payload)
    _write(p / "timeline.json", t)
    _write(p / "run.json", settings)
    with pytest.raises(ValueError):
        run()
    assert not engine.calls


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r["tracks"].pop(1),
        lambda r: r.update(duration_ms=101),
        lambda r: r["metadata"]["asr"].update(use_itn=True),
        lambda r: r["tracks"][1]["utterances"][0].update(end_ms=101),
        lambda r: r["tracks"][1]["utterances"][0]["tokens"].reverse(),
        lambda r: r["tracks"][1]["utterances"][0]["tokens"][0].update(time_ms=0),
        lambda r: r["tracks"][1]["utterances"].append(_utterance("重复")),
    ],
)
def test_rejects_invalid_asr_return(bench, mutation):
    run, engine = bench
    engine.problem = mutation
    with pytest.raises(ValueError):
        run()
