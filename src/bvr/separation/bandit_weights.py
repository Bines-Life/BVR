"""Decode the fixed, checksum-verified BandIt v2 two-head tensor layout (no pickle)."""

import json
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn


def read_sections(path: Path) -> dict[str, torch.Tensor]:
    # ensure_models checks the pinned size and SHA before supplying this path.
    data = path.read_bytes()
    magic, version, size, _ = struct.unpack_from("<4sIII", data)
    if (magic, version) != (b"BQT1", 2) or size > 65536:
        raise ValueError("不支持的 BandIt 权重格式")
    manifest = json.loads(data[16 : 16 + size])
    start = len(data) - manifest["payloadByteLength"]
    if manifest["format"] != "BQT2" or start < 16 + size:
        raise ValueError("无效的 BandIt 权重布局")
    sections = {}
    for name, section in manifest["sections"].items():
        packed = section["dtype"] == "u32" and name.endswith(("W", "Wih", "Whh"))
        dtype = np.dtype(
            "<f2" if packed else {"f32": "<f4", "u32": "<u4"}[section["dtype"]]
        )
        shape = (*section["shape"], 2) if packed else section["shape"]
        raw = np.frombuffer(
            data,
            dtype=dtype,
            count=section["byteLength"] // dtype.itemsize,
            offset=start + section["offset"],
        ).reshape(shape)
        sections[name] = torch.from_numpy(
            raw.astype(np.int64 if dtype.kind == "u" else np.float32)
        )
    return sections


def unpack_gru(weights, layer):
    """Unpack reset/update/new gates and the separate input/hidden biases in both directions."""
    gru = nn.GRU(128, 256, bidirectional=True, batch_first=True)
    params = {}
    for direction, suffix in enumerate(("", "_reverse")):
        for key, field in (("weight_ih", "seqGruWih"), ("weight_hh", "seqGruWhh")):
            packed = weights[field][layer, direction]
            params[key + "_l0" + suffix] = packed.permute(0, 2, 1, 3).reshape(768, -1)
        bias = weights["seqGruB"][layer, direction]
        params["bias_ih_l0" + suffix] = bias[:3].reshape(-1)
        params["bias_hh_l0" + suffix] = bias[3:].reshape(-1)
    gru.load_state_dict(params)
    return gru.eval()
