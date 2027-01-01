"""SDK 选项在进入模型加载或文件操作前的类型检查。"""

from __future__ import annotations

import numpy as np


def boolean(value: object, name: str) -> bool:
    """只接受布尔标量，避免将字符串 "False" 等非空对象视作授权。"""
    # 代理对象可以让 isinstance(value, bool) 返回 True，不应执行代理的 __bool__。
    if type(value) is not bool and type(value) is not np.bool_:
        raise TypeError(f"{name} 必须是布尔值")
    return bool(value)
