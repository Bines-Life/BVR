"""解码校验过校验和的 BandIt v2 双头权重张量布局，全程不用 pickle 喵。"""

import json
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn


def read_sections(path: Path) -> dict[str, torch.Tensor]:
    """读取 `.bqt` 权重文件并解析成 `{section 名: tensor}` 字典，格式不对就抛 `ValueError`。

    文件头是 `BQT1` 魔数加版本号和 manifest 长度，payload 从文件末尾往前推喵。
    """
    # 路径由 ensure_models 在交付前校验过固定大小和 SHA。
    data = path.read_bytes()
    magic, version, size, _ = struct.unpack_from("<4sIII", data)
    # manifest 超过 64 KiB 基本可以断定文件坏了，直接拒绝。
    if (magic, version) != (b"BQT1", 2) or size > 65536:
        raise ValueError("不支持的 BandIt 权重格式")
    manifest = json.loads(data[16 : 16 + size])
    start = len(data) - manifest["payloadByteLength"]
    # payload 不能和头部重叠，否则布局无效。
    if manifest["format"] != "BQT2" or start < 16 + size:
        raise ValueError("无效的 BandIt 权重布局")
    sections = {}
    for name, section in manifest["sections"].items():
        # GRU 权重用 u32 打包成成对的 f16，只有 W/Wih/Whh 走这条路径。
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
        # 无符号整型保持 int64 当索引用，浮点统一转成 float32。
        sections[name] = torch.from_numpy(
            raw.astype(np.int64 if dtype.kind == "u" else np.float32)
        )
    return sections


def unpack_gru(weights, layer):
    """解包某一层双向 GRU 的 reset/update/new 门以及分开的输入、隐状态偏置，返回 eval 模式的 `nn.GRU`。"""
    gru = nn.GRU(128, 256, bidirectional=True, batch_first=True)
    params = {}
    for direction, suffix in enumerate(("", "_reverse")):
        for key, field in (("weight_ih", "seqGruWih"), ("weight_hh", "seqGruWhh")):
            packed = weights[field][layer, direction]
            # 打包格式是 (3 门, 输入, 隐藏) 的转置布局，permute 后拼成 PyTorch 的 (3*隐藏, 输入)。
            params[key + "_l0" + suffix] = packed.permute(0, 2, 1, 3).reshape(768, -1)
        bias = weights["seqGruB"][layer, direction]
        # 前 3 段是 input 偏置，后 3 段是 hidden 偏置，模型里这两组是分开存的。
        params["bias_ih_l0" + suffix] = bias[:3].reshape(-1)
        params["bias_hh_l0" + suffix] = bias[3:].reshape(-1)
    gru.load_state_dict(params)
    return gru.eval()
