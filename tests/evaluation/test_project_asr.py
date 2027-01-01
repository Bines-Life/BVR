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


def _snapshot(project):
    from benchmarks.bvr_dialogue_46.separate import output_hashes

    run = _read(project / "run.json")
    run["outputs"] = output_hashes(project)
    _write(project / "run.json", run)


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
                "speaker_count_estimated": True,
                "speaker_count_mode": "adaptive",
                "blind_speaker_separation_enabled": True,
                "gallery_guided_requested": False,
                "gallery_recursive_separation": False,
                "gallery_local_reference": False,
                "gallery_model": None,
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
    _snapshot(project)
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

    def run(itn=False, *, legacy=False):
        return project_asr.evaluate(
            tmp_path, tmp_path / "private_models", itn=itn, allow_legacy=legacy
        )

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
    assert report["outputs_verified"] is True
    assert report["audio"]["count_correct"] == report["audio"]["all_8db"] == 2
    total = report["total"]
    assert total["project"]["error_rate"] == 0.1
    assert total["project"]["substitutions"] == 1
    assert total["clean"]["error_rate"] == 0
    assert total["project_audio_aligned"] == total["project"]
    assert total["clean_by_speaker"] == total["clean"]
    assert [c["audio_match_slots"] for c in report["cases"]] == [[0], [0]]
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
    _snapshot(p)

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
    assert d["cases"][0]["audio_match_slots"] == [None]
    assert d["cases"][1]["audio_match_slots"] == [0]
    assert d["total"]["project_audio_aligned"] == d["total"]["project"]


@pytest.mark.parametrize("missing", [False, True])
def test_waveform_assignment_exposes_swapped_words(bench, tmp_path, missing):
    from benchmarks.bvr_turns.score_audio import score_case

    run, engine = bench
    source, project = (tmp_path / name / "A" for name in ("cases", "projects"))
    manifest = _read(tmp_path / "manifest.json")
    case = manifest["cases"][0]
    case["count"] = 2
    case["timing"] = "simultaneous"
    case["speakers"].append(
        {"speaker": "second_person", "reference": "ref-2.wav", "text": "星"}
    )
    _write(tmp_path / "manifest.json", manifest)
    first = sf.read(source / "mix.wav", dtype="float32")[0]
    second = np.random.default_rng(5).normal(0, 0.07, len(first)).astype("f")
    sf.write(source / "ref-2.wav", second, 16000, subtype="FLOAT")
    sf.write(source / "background.wav", -second, 16000, subtype="FLOAT")
    # 反相匹配、静音、常量和额外弱轨。下标为原工程的语音轨次序。
    stems = {
        "empty": np.zeros_like(first),
        "right_voice": np.zeros_like(first) if missing else second,
        "dc": np.full_like(first, 0.01),
        "left_voice": -first,
        "quiet": np.sign(first) * np.float32(1e-5),
    }
    tl = _read(project / "timeline.json")
    voice = tl["tracks"].pop(1)
    tl["metadata"]["speakers_extracted"] = len(stems)
    for name, audio in stems.items():
        sf.write(project / f"{name}.wav", audio, 16000, subtype="FLOAT")
        tl["tracks"].append({**voice, "track_id": name, "file": f"{name}.wav"})
    sf.write(
        project / "background.wav", first - sum(stems.values()), 16000, subtype="FLOAT"
    )
    _write(project / "timeline.json", tl)
    _snapshot(project)
    original = score_case(tmp_path, case)
    assert "audio_match_slots" not in original
    scored = score_case(tmp_path, case, include_audio_match_slots=True)
    expected = [3, None if missing else 1]
    assert scored.pop("audio_match_slots") == expected
    assert original == scored

    def reverse(result):
        if result["metadata"]["speakers_extracted"] < 2:
            return
        # 返回顺序不是分轨顺序。两条真语音互换文字，其他轨都给出额外字幕。
        for t in result["tracks"]:
            if t["kind"] == "speech":
                key = t["track_id"]
                text = {"right_voice": "明", "left_voice": "星"}.get(key, "错")
                t["utterances"] = [{**_utterance(text), "track_id": key}]
        result["tracks"].reverse()

    single = engine.transcribe

    def swapped_clean(self, path):
        if path.parent.name != "A":
            return single(self, path)
        text = "星" if path.name == "ref-1.wav" else "明"
        return [SimpleNamespace(to_dict=lambda: _utterance(text))]

    engine.problem, engine.transcribe = reverse, swapped_clean
    report = run()
    row = report["cases"][0]
    assert row["audio_match_slots"] == expected
    assert row["project"]["errors"] == row["project"]["insertions"] == 3
    assert row["clean"]["errors"] == 0
    assert row["clean_by_speaker"]["substitutions"] == 2
    aligned = row["project_audio_aligned"]
    assert aligned["substitutions"] == (1 if missing else 2)
    assert aligned["insertions"] == (4 if missing else 3)
    assert aligned["deletions"] == (1 if missing else 0)
    errors = 6 if missing else 5
    assert aligned["error_rate"] == errors / 2
    assert report["total"]["project_audio_aligned"]["error_rate"] == errors / 11
    groups = report["groups"]["timing"]
    assert groups["simultaneous"]["project_audio_aligned"] == aligned
    for key in ("left_voice", "second_person", "right_voice", "错", "明"):
        assert key not in json.dumps(report, ensure_ascii=False)


@pytest.mark.parametrize("level", [0.0, 1e-5, 0.05])
def test_silent_or_constant_track_cannot_claim_correct_words(bench, tmp_path, level):
    run, engine = bench
    project = tmp_path / "projects" / "A"
    mix = sf.read(project / "master.wav", dtype="float32")[0]
    y = np.full_like(mix, level)
    if level == 1e-5:
        y[::2] *= -1
    sf.write(project / "voice.wav", y, 16000, subtype="FLOAT")
    sf.write(project / "background.wav", mix - y, 16000, subtype="FLOAT")
    _snapshot(project)
    engine.problem = lambda result: result["tracks"][1]["utterances"][0].update(
        text="明"
    )
    row = run()["cases"][0]
    assert row["audio_match_slots"] == [None]
    assert row["project"]["errors"] == 0
    aligned = row["project_audio_aligned"]
    assert aligned["deletions"] == aligned["insertions"] == 1
    assert aligned["errors"] == 2


@pytest.mark.parametrize("fill", [0.0, 0.1])
def test_reference_without_speech_energy_fails_before_decoding(bench, tmp_path, fill):
    run, engine = bench
    source = tmp_path / "cases" / "B"
    x = sf.read(source / "mix.wav", dtype="float32")[0]
    sf.write(source / "ref-1.wav", np.full_like(x, fill), 16000, subtype="FLOAT")
    sf.write(source / "background.wav", x - fill, 16000, subtype="FLOAT")
    with pytest.raises(ValueError, match="参考"):
        run()
    assert not engine.calls


def test_quiet_sparse_signal_and_tied_waveforms_keep_original_slot(bench, tmp_path):
    from benchmarks.bvr_turns.score_audio import score_case

    source, project = (tmp_path / name / "A" for name in ("cases", "projects"))
    case = _read(tmp_path / "manifest.json")["cases"][0]
    mix = sf.read(source / "mix.wav", dtype="float32")[0]
    y = np.zeros_like(mix)
    y[600:610] = np.nextafter(np.float32(1e-5), np.float32(1.0))
    sf.write(source / "ref-1.wav", y, 16000, subtype="FLOAT")
    sf.write(source / "background.wav", mix - y, 16000, subtype="FLOAT")
    tl = _read(project / "timeline.json")
    voice = tl["tracks"][1]
    tl["tracks"].append({**voice, "file": "copy.wav", "track_id": "copy"})
    sf.write(project / "voice.wav", y, 16000, subtype="FLOAT")
    sf.write(project / "copy.wav", y, 16000, subtype="FLOAT")
    sf.write(project / "background.wav", mix - 2 * y, 16000, subtype="FLOAT")
    tl["metadata"]["speakers_extracted"] = 2
    _write(project / "timeline.json", tl)
    _snapshot(project)
    row = score_case(tmp_path, case, include_audio_match_slots=True)
    assert row["audio_match_slots"] == [0]
    assert row["predicted"] == 2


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


@pytest.mark.parametrize(
    "change",
    [
        {"speaker_count_estimated": False},
        {"gallery_model": "campplus"},
        {"gallery_recursive_separation": True},
        {"gallery_local_reference": True},
        {"gallery_guided_requested": True},
        {"speaker_count_mode": "threshold"},
        {"blind_speaker_separation_enabled": False},
    ],
)
def test_actual_configuration_beats_stale_run_settings(bench, tmp_path, change):
    run, engine = bench
    p = tmp_path / "projects" / "A"
    t = _read(p / "timeline.json")
    t["metadata"].update(change)
    _write(p / "timeline.json", t)
    _snapshot(p)
    with pytest.raises(ValueError, match="非盲"):
        run(legacy=True)
    assert not engine.calls


def test_legacy_is_explicit_and_cannot_hide_invalid_outputs(bench, tmp_path):
    run, engine = bench
    for index, key in enumerate("AB"):
        p = tmp_path / "projects" / key / "run.json"
        record = _read(p)
        del record["outputs"]
        _write(p, record)
        with pytest.raises(ValueError):
            run()
        if index == 0:
            with pytest.raises(ValueError, match="混用"):
                run(legacy=True)
    assert not engine.calls
    assert run(legacy=True)["outputs_verified"] is False
    for invalid in (None, {}, {"timeline.json": "0" * 64}):
        _write(p, {**record, "outputs": invalid})
        with pytest.raises(ValueError, match="音轨已改动"):
            run(legacy=True)


@pytest.mark.parametrize(
    "name", ["timeline.json", "voice.wav", "master.wav", "background.wav"]
)
def test_changed_outputs_invalidate_cache_and_score(bench, tmp_path, name):
    from benchmarks.bvr_dialogue_46.separate import separate

    run, engine = bench
    p = tmp_path / "projects" / "A"
    settings = _read(p / "run.json")["inputs"]
    settings.pop("mix_sha256")
    job = (tmp_path / "cases" / "A" / "mix.wav", p, settings)
    (p / "timeline.asr.json").write_bytes(b"different captions")
    assert separate(job) == ("A", "cached")
    with (p / name).open("ab") as target:
        target.write(b" ")
    with pytest.raises(ValueError, match="outputs"):
        separate(job)
    with pytest.raises(ValueError, match="音轨已改动"):
        run(legacy=True)
    assert not engine.calls


def test_turn_accounting_rejects_missing_duplicate_and_misplaced_turns(bench, tmp_path):
    import copy

    from benchmarks.project_asr import _turns

    paths = {}
    turns = []
    speakers = []
    for i, role in enumerate("AB"):
        x = np.zeros(1600, np.float32)
        x[400 * i + 100 : 400 * i + 300] = 0.05
        x[400 * i + 900 : 400 * i + 1100] = -0.05
        paths[role] = tmp_path / (role + ".wav")
        sf.write(paths[role], x, 16000, subtype="FLOAT")
        speakers.append({"role": role, "speaker": role, "text": "first second"})
    for i, role in enumerate("ABAB"):
        turns.append(
            {
                "role": role,
                "speaker": role,
                "text": "first" if i < 2 else "second",
                "start": i * 400,
                "end": (i + 1) * 400,
            }
        )
    case = {
        "sequence": "ABAB",
        "speakers": speakers,
        "count": 2,
        "turns": turns,
        "pairs": [{"roles": "AB"}],
        "timing": "turns",
    }
    _turns(case, paths)
    for change in (
        lambda c: c.update(turns=[]),
        lambda c: c.update(sequence=""),
        lambda c: c["turns"][1].update(speaker="A"),
        lambda c: c["turns"][1].update(text="wrong"),
        lambda c: c["turns"][1].update(start=399),
        lambda c: c["turns"][3].update(end=1601),
        lambda c: c["turns"][1].update(end=450),
        lambda c: c["turns"][1].update(end=620),
        lambda c: c["turns"].pop(),
        lambda c: c["pairs"][0].update(roles="AZ"),
    ):
        damaged = copy.deepcopy(case)
        change(damaged)
        with pytest.raises(ValueError):
            _turns(damaged, paths)
