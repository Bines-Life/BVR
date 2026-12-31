"""所有监听轨道共用一个输出流、一个采样时钟喵。"""

from __future__ import annotations

from threading import Lock

import numpy as np
import sounddevice as sd

from ..timeline import TrackKind
from .session import Lane


class Monitor:
    """多轨试听引擎：统一混音、静音、独奏与定位，全部走同一个 sounddevice 输出流喵。"""

    def __init__(self) -> None:
        """查询默认输出设备的采样率和声道数，并初始化各轨状态喵。"""
        try:
            device = sd.query_devices(kind="output")
            self.rate = int(device["default_samplerate"])
            # 监视器最多只用双声道，单声道设备也能凑合
            self.channels = min(2, int(device["max_output_channels"]))
        except sd.PortAudioError:
            # 没有输出设备也能正常打开和分解文件，给个保守的默认值
            self.rate, self.channels = 48000, 2
        self.lanes: tuple[Lane, ...] = ()
        self.muted: set[int] = set()
        self.solo: int | None = 0  # None 表示选中“输出混音”
        self.frame = 0
        self.active: frozenset[int] = frozenset()
        self._lock = Lock()
        self._stream: sd.OutputStream | None = None

    @property
    def length(self) -> int:
        """返回当前最长轨的样本数；还没有轨道时为 0 喵。"""
        return len(self.lanes[0].samples) if self.lanes else 0

    @property
    def playing(self) -> bool:
        """输出流存在且处于活动状态时返回 True 喵。"""
        return self._stream is not None and self._stream.active

    def load(self, lanes: tuple[Lane, ...], *, keep_input: bool = False) -> None:
        """换上一组新轨道；`keep_input` 为真时保留输入轨的静音状态和播放位置喵。

        默认会先暂停。若存在 residual（背景轨），与它重叠的并列视图默认静音，免得叠着响。
        """
        if not keep_input:
            self.pause()
        with self._lock:
            self.lanes = lanes
            # 并列视图和 residual 重叠，所以在输出混音里默认静音
            parallel = {TrackKind.MUSIC, TrackKind.ANIMAL, TrackKind.ENVIRONMENT}
            has_residual = any(lane.kind == TrackKind.BACKGROUND for lane in lanes)
            muted = {
                i
                for i, lane in enumerate(lanes)
                if lane.kind != TrackKind.MASTER
                and (
                    lane.in_remix is False
                    or (
                        lane.in_remix is None and has_residual and lane.kind in parallel
                    )
                )
            }
            # 分解完成重载时，输入轨原来的静音选择要保留
            if keep_input and 0 in self.muted:
                muted.add(0)
            self.muted = muted
            self.solo = 0
            # 播放中途重载就把位置夹到新长度内，否则回到开头
            self.frame = min(self.frame, self.length) if keep_input else 0
            self.active = frozenset()

    def mute(self, index: int, muted: bool) -> None:
        """设置某条轨道的静音状态；静音时顺便把它从当前活跃集合里摘掉喵。"""
        with self._lock:
            if muted:
                self.muted.add(index)
                self.active = self.active - {index}
            else:
                self.muted.discard(index)

    def seek(self, fraction: float) -> None:
        """按 0~1 的比例定位播放位置，越界会被夹回区间内喵。"""
        with self._lock:
            self.frame = round(np.clip(fraction, 0, 1) * self.length)
            self.active = frozenset()

    def play(self, solo: int | None) -> None:
        """从当前位置开始播放指定轨道，`solo=None` 表示播放输出混音喵。"""
        # 没轨道，或者只有一轨却想听混音，都没必要开流
        if not self.lanes or (solo is None and len(self.lanes) < 2):
            return
        if not self.playing or self.frame == self.length:
            self.pause()  # 流已经播完的话先释放，再重新建流
        with self._lock:
            self.solo = solo
            if self.frame >= self.length:
                self.frame = 0
            self.active = frozenset()
        if self._stream is None:
            try:
                # blocksize 取 20 ms（rate // 50），延迟和稳定性折中
                self._stream = sd.OutputStream(
                    samplerate=self.rate,
                    channels=self.channels,
                    dtype="float32",
                    blocksize=max(1, self.rate // 50),
                    latency="low",
                    callback=self._callback,
                )
                self._stream.start()
            except (sd.PortAudioError, ValueError):
                self.pause()
                raise

    def pause(self) -> None:
        """中止并关闭输出流，同时清空活跃轨道集合喵。"""
        if self._stream is not None:
            self._stream.abort()
            self._stream.close()
            self._stream = None
        self.active = frozenset()

    def _callback(self, output, frames, timing, status) -> None:
        """PortAudio 回调：填一块数据，播到末尾就通知流停止喵。"""
        if self.render(output):
            raise sd.CallbackStop

    def render(self, output: np.ndarray) -> bool:
        """填充一个设备缓冲块；排入最后一段样本后返回 True 喵。

        会累加当前选中的轨道、按需把多声道折叠成单声道、裁剪到 [-1, 1]，
        并更新 `active` 和 `frame`。播放完成时 `frame == length`。
        """
        output.fill(0)
        with self._lock:
            end = min(self.frame + len(output), self.length)
            count = end - self.frame
            active = set()
            # solo=None 时混所有分离轨（跳过下标 0 的输入母带），否则只播这一条
            indices = range(1, len(self.lanes)) if self.solo is None else (self.solo,)
            for index in indices:
                if index in self.muted or not count:
                    continue
                lane = self.lanes[index]
                block = lane.samples[self.frame : end]
                # 不能在回调块中判断反相，局部相反的普通立体声仍然取平均。
                if output.shape[1] == 1 and block.shape[1] > 1:
                    block = (
                        block[:, :1]
                        if lane.inverted_stereo
                        else block.mean(axis=1, keepdims=True)
                    )
                output[:count] += block
                # 用 -55 dBFS 的 RMS 门限判断这一轨是否真的在响
                if np.mean(np.square(block)) > 10 ** (-55 / 10):
                    active.add(index)
            np.clip(output[:count], -1, 1, out=output[:count])
            self.active = frozenset(active)
            self.frame = end
            return end == self.length
