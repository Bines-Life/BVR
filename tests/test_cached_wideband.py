"""额外复核不能把一次本地缺失记成常规分离曾经尝试过加载。"""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from pickle import UnpicklingError
from unittest.mock import Mock

import numpy as np
import pytest

import bvr.separation.wideband as mod


@pytest.fixture
def cached(tmp_path, monkeypatch):
    sep = mod.WidebandSeparator(tmp_path, download=True, sources=2)
    data = b"pinned weights"
    sep.asset = replace(
        sep.asset,
        filename="weights.pth",
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )
    path = tmp_path / sep.asset.filename
    locate = Mock(return_value=path)
    monkeypatch.setattr(mod, "wideband_checkpoint", locate)
    monkeypatch.setattr(sep, "_infer", lambda x: x)
    return sep, data, path, locate


def test_cached_request_cannot_download_or_mix_different_files(cached, monkeypatch):
    sep, data, path, locate = cached
    x = np.ones(31000, np.float32)
    assert not sep.has_local_weights
    locate.assert_not_called()
    assert sep.separate_cached(x) is None
    path.write_bytes(data[::-1])
    assert sep.has_local_weights  # 预检只看文件，实际读取仍会拒绝错误摘要。
    assert sep.separate_cached(x) is None
    assert not sep._attempted
    path.write_bytes(data)

    def load(stream, n):
        assert isinstance(stream, BytesIO) and n == 2
        path.write_bytes(data[::-1])
        assert stream.read() == data
        return object()

    loader = Mock(side_effect=load)
    monkeypatch.setattr(mod, "_load", loader)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(sep.separate_cached, [x] * 12))
    assert all(v is x for v in results)
    assert sep.separate(x) is x and sep.download
    loader.assert_called_once()
    locate.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        ValueError,
        ImportError,
        OSError,
        RuntimeError,
        EOFError,
        KeyError,
        UnpicklingError,
    ],
)
def test_cached_failure_preserves_later_download(cached, monkeypatch, error):
    sep, data, path, locate = cached
    path.write_bytes(data)
    loader = Mock(side_effect=[error("bad"), object()])
    monkeypatch.setattr(mod, "_load", loader)
    x = np.ones(24000, np.float32)
    assert sep.separate_cached(x) is None
    assert sep.download and not sep._attempted
    locate.assert_not_called()
    assert sep.separate(x) is x
    locate.assert_called_once_with(sep.root, download=True, asset=sep.asset)
    assert sep.separate_cached(x) is x
    assert loader.call_count == 2


def test_cached_preflight_does_not_follow_a_symlink_loop(cached):
    sep, _, path, locate = cached
    try:
        path.symlink_to(path)
    except (OSError, NotImplementedError):
        pytest.skip("symlink not available")
    assert not sep.has_local_weights
    locate.assert_not_called()
