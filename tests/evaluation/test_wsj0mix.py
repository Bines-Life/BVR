import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from bvr.cli.parser import build_parser
from bvr.evaluation import wsj0mix


@pytest.mark.parametrize("count", [2, 3])
def test_wsj0mix_renders_fixed_count_at_mixture_gain(tmp_path, monkeypatch, count):
    time = np.arange(8001) / 16000
    refs = np.stack(
        [0.1 * np.sin(2 * np.pi * hz * time) for hz in (220, 440, 660)[:count]]
    )
    mix = refs.sum(axis=0).astype(np.float32)
    path = tmp_path / "mix.wav"
    sf.write(path, mix, 16000, subtype="FLOAT")
    out = tmp_path / "result"
    out.mkdir()
    args = build_parser().parse_args(
        ["evaluate", "wsj0mix", str(path), str(out), "--sources", str(count)]
    )

    def model(n, checkpoint):
        assert n == count and checkpoint is None

        def separate(audio):
            np.testing.assert_array_equal(audio, mix)
            return (refs * np.array([0.3, -2.5, 1.7][:count])[:, None]).astype(
                np.float32
            )

        return SimpleNamespace(separate=separate)

    monkeypatch.setattr(wsj0mix, "_separator", model)
    project = wsj0mix.export_wsj0mix(path, out, sources=args.sources)
    assert json.loads((out / "timeline.json").read_text()) == project.to_dict()
    assert project.models == (f"sepformer-wsj0{count}mix",)
    for ref, track in zip(refs, project.tracks[1:], strict=True):
        assert track.speaker_id is None and track.models == project.models
        audio, rate = sf.read(out / track.file, dtype="float32")
        assert rate == 16000
        np.testing.assert_allclose(audio, ref, atol=2e-8)
    with pytest.raises(ValueError, match="工程目录"):
        wsj0mix.export_wsj0mix(path, out, sources=count)
