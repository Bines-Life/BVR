"""本地双人分离内核。假会话只检查文件和张量边界，不依赖外部权重。"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import onnxruntime as ort
import pytest

from bvr import ModelError, ModelUnavailableError
from bvr.models import storage
from bvr.separation import _pair_kernel as mod

SIZE = 64_000
DATA = b"test model"


@pytest.fixture
def model(tmp_path, monkeypatch):
    path = tmp_path / "本地 #1 %20.onnx"
    path.write_bytes(DATA)
    monkeypatch.setattr(
        mod,
        "_WEIGHTS",
        mod._WEIGHTS._replace(size=len(DATA), sha256=hashlib.sha256(DATA).hexdigest()),
    )
    session = Mock()
    session.get_providers.return_value = ["CPUExecutionProvider"]
    session.get_inputs.return_value = [
        SimpleNamespace(name="mix", type="tensor(float)", shape=[1, SIZE])
    ]
    session.get_outputs.return_value = [
        SimpleNamespace(name="sources", type="tensor(float)", shape=[2, SIZE])
    ]
    create = Mock(return_value=session)
    monkeypatch.setattr(ort, "InferenceSession", create)
    monkeypatch.setenv("BVR_MODELS_DIR", str(tmp_path / "unused"))
    for entry in ("default_models_dir", "_DownloadLock", "urlopen"):
        monkeypatch.setattr(storage, entry, lambda *a, **kw: pytest.fail("model cache"))
    yield path, create, session
    assert not (tmp_path / "unused").exists()


def test_load_once_from_verified_bytes_and_keep_raw_samples(
    model, monkeypatch, tmp_path
):
    path, create, session = model
    monkeypatch.chdir(tmp_path)
    path.chmod(0o444)
    try:
        kernel = mod.PairKernel(path.name, num_threads=np.uint16(2))
    finally:
        path.chmod(0o600)
    path.write_bytes(DATA[::-1])
    monkeypatch.chdir(tmp_path.parent)
    assert mod.WINDOW_SAMPLES == 4 * mod.SAMPLE_RATE == SIZE
    assert create.call_args.args == (DATA,)
    assert create.call_args.kwargs["providers"] == ["CPUExecutionProvider"]
    options = create.call_args.kwargs["sess_options"]
    assert options.intra_op_num_threads == 2 and options.inter_op_num_threads == 1
    assert options.get_session_config_entry("session.intra_op.allow_spinning") == "0"

    # 模拟复用输出缓冲、原地修改输入的后端。调用者不应看到后续调用的改动。
    buffer = np.empty((SIZE, 2), dtype=np.float32).T

    def infer(names, feed):
        assert names == ["sources"] and list(feed) == ["mix"]
        x = feed["mix"]
        assert x.dtype == np.float32 and x.flags.c_contiguous and x.shape == (1, SIZE)
        buffer[:] = (x[0], -x[0])
        x.fill(0)
        return [buffer]

    session.run.side_effect = infer
    signal = np.linspace(-2, 2, 2 * SIZE, dtype=">f4")[::-2]
    signal.flags.writeable = False
    before = signal.copy()
    first = kernel.run(signal)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(kernel.run, [before * k for k in (0, 1, 2)]))
    for value, result in enumerate(results):
        np.testing.assert_array_equal(result[0], value * before)
        np.testing.assert_array_equal(result[1], -value * before)
    assert first.dtype == np.float32 and first.flags.c_contiguous
    np.testing.assert_array_equal(first, np.stack((before, -before)))
    np.testing.assert_array_equal(signal, before)
    create.assert_called_once()


@pytest.mark.parametrize(
    "threads",
    [
        True,
        np.bool_(False),
        -1,
        0,
        2.0,
        "2",
        33,
        np.uint64(2**63),
        np.timedelta64(2, "s"),
    ],
)
def test_check_threads_before_weights(model, threads):
    path, create, _ = model
    path.unlink()
    with pytest.raises(ValueError, match="num_threads"):
        mod.PairKernel(path, num_threads=threads)
    create.assert_not_called()


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "short",
        "same_size",
        "directory",
        "fifo",
        "nul",
        "slash",
        "dot",
        "step",
    ],
)
def test_bad_weights_never_reach_inference_session(model, case):
    path, create, _ = model
    source = path
    if case == "missing":
        path.unlink()
    elif case == "short":
        path.write_bytes(DATA[:-1])
    elif case == "same_size":
        path.write_bytes(DATA[::-1])
    elif case == "directory":
        source = path.parent
    elif case == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("named pipes unavailable")
        path.unlink()
        os.mkfifo(path)
    elif case == "step":
        source = path / ".." / path.name
    else:
        source = str(path) + {"nul": "\0.bad", "slash": "/", "dot": "/."}[case]
    with pytest.raises(ModelUnavailableError if case == "missing" else ModelError):
        mod.PairKernel(source)
    create.assert_not_called()


@pytest.mark.parametrize(
    "source", [None, False, DATA, 1, pytest.param(Mock(spec=str), id="spoofed-str")]
)
def test_only_explicit_file_paths(model, source):
    _, create, _ = model
    with pytest.raises(TypeError):
        mod.PairKernel(source)
    create.assert_not_called()


def test_links_follow_filesystem_parent_steps(model, tmp_path):
    path, create, _ = model
    nested = tmp_path / "nested"
    nested.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(nested, target_is_directory=True)
    except OSError:
        pytest.skip("directory links unavailable")
    mod.PairKernel(alias / ".." / path.name, num_threads=32)
    assert create.call_args.kwargs["sess_options"].intra_op_num_threads == 32
    alias.unlink()
    alias.symlink_to(tmp_path / "missing", target_is_directory=True)
    with pytest.raises(ModelError):
        mod.PairKernel(alias / ".." / path.name)
    create.assert_called_once()


@pytest.mark.parametrize("side", ["inputs", "outputs"])
@pytest.mark.parametrize(
    "case", ["empty", "extra", "name", "type", "dynamic", "float", "rank"]
)
def test_require_exact_onnx_nodes(model, side, case):
    path, _, session = model
    nodes = getattr(session, "get_" + side).return_value
    if case == "empty":
        nodes.clear()
    elif case == "extra":
        nodes.append(nodes[0])
    elif case == "name":
        nodes[0].name = "audio"
    elif case == "type":
        nodes[0].type = "tensor(double)"
    elif case == "dynamic":
        nodes[0].shape[-1] = None
    elif case == "float":
        nodes[0].shape[-1] = float(SIZE)
    else:
        nodes[0].shape.append(1)
    with pytest.raises(ModelError):
        mod.PairKernel(path)


@pytest.mark.parametrize("case", ["provider", "session", "run", "interrupted"])
def test_backend_errors_and_retry(model, case):
    path, create, session = model
    if case == "session":
        create.side_effect = RuntimeError("cannot load")
    elif case == "provider":
        session.get_providers.return_value = ["CUDAExecutionProvider"]
    else:
        kernel = mod.PairKernel(path)
        window = np.zeros(SIZE, np.float32)
        session.run.side_effect = [
            KeyboardInterrupt()
            if case == "interrupted"
            else RuntimeError("run failed"),
            [np.zeros((2, SIZE), np.float32)],
        ]
        with pytest.raises(KeyboardInterrupt if case == "interrupted" else ModelError):
            kernel.run(window)
        assert not kernel.run(window).any()
        return
    with pytest.raises(ModelError):
        mod.PairKernel(path)


@pytest.mark.parametrize("side", ["input", "output"])
@pytest.mark.parametrize(
    "case", ["dtype", "short", "rank", "nan", "inf", "masked", "list"]
)
def test_reject_malformed_windows(model, side, case):
    path, _, session = model
    kernel = mod.PairKernel(path)
    x = np.zeros(SIZE if side == "input" else (2, SIZE), dtype=np.float32)
    if case == "dtype":
        x = x.astype(np.float64)
    elif case == "short":
        x = x[..., :-1]
    elif case == "rank":
        x = x[None, :]
    elif case == "masked":
        x = np.ma.array(x, mask=False)
    elif case == "list":
        x = x.tolist()
    else:
        x.flat[-1] = float(case)
    if side == "input":
        with pytest.raises((TypeError, ValueError)):
            kernel.run(x)
        session.run.assert_not_called()
    else:
        session.run.return_value = [x]
        with pytest.raises(ModelError):
            kernel.run(np.zeros(SIZE, np.float32))


@pytest.mark.parametrize("case", ["none", "empty", "multiple", "batch"])
def test_require_exactly_one_output_tensor(model, case):
    path, _, session = model
    y = np.zeros((2, SIZE), np.float32)
    session.run.return_value = {
        "none": None,
        "empty": [],
        "multiple": [y, y],
        "batch": y[None],
    }[case]
    with pytest.raises(ModelError):
        mod.PairKernel(path).run(y[0])
