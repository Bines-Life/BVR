"""Decomposer 测试共用的假 embedder 和合成 Soundscape 帧，替身都是本喵亲手捏的喵。"""

from __future__ import annotations

import numpy as np

from bvr.errors import BvrError
from bvr.soundscape import SoundscapeFrame


class _FrequencyEmbedder:
    """把 220 Hz 正弦波映射成说话人 A、440 Hz 映射成说话人 B 的假 embedder。"""

    def __init__(self) -> None:
        """固定 16 kHz 采样率，和测试里的合成音频对齐。"""
        self.sample_rate = 16000

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """按频谱峰值频率返回二维 one-hot 向量；静音直接抛错。"""
        audio = np.asarray(samples, dtype=np.float64)
        # 全零或近静音没有可用的声纹，别想蒙混过关
        if len(audio) == 0 or float(np.mean(audio**2)) < 1e-10:
            raise BvrError("静音无法提取声纹")
        spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
        frequencies = np.fft.rfftfreq(len(audio), d=1.0 / sample_rate)
        peak = float(frequencies[int(np.argmax(spectrum))])
        # 330 Hz 是 220/440 两个测试音的中点分界
        if peak < 330.0:
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0], dtype=np.float32)


def _tone(frequency: float, amplitude: float, seconds: float) -> np.ndarray:
    """生成指定频率、幅度和时长的 float32 余弦测试音。"""
    time = np.arange(round(seconds * 16000), dtype=np.float64) / 16000.0
    return (amplitude * np.cos(2 * np.pi * frequency * time)).astype(np.float32)


class _ThreeBandEmbedder:
    """把 220/440/660 Hz 测试音映射成三个正交说话人的假 embedder，顺便记录伴奏泄漏比例。"""

    def __init__(self) -> None:
        """把伴奏泄漏比例的最大值初始化为 0、最小值初始化为正无穷。"""
        self.max_accompaniment_ratio = 0.0
        self.min_accompaniment_ratio = float("inf")

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """按峰值频率返回三维 one-hot 向量，并更新 110 Hz 伴奏能量的统计。"""
        audio = np.asarray(samples, dtype=np.float64)
        if len(audio) == 0 or float(np.mean(audio**2)) < 1e-10:
            raise BvrError("静音无法提取声纹")
        spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
        frequencies = np.fft.rfftfreq(len(audio), d=1.0 / sample_rate)
        # 110 Hz 是伴奏探针频点，用相对主峰的能量比例衡量泄漏
        accompaniment_index = int(np.argmin(np.abs(frequencies - 110.0)))
        self.max_accompaniment_ratio = max(
            self.max_accompaniment_ratio,
            float(spectrum[accompaniment_index] / max(1e-12, np.max(spectrum))),
        )
        self.min_accompaniment_ratio = min(
            self.min_accompaniment_ratio,
            float(spectrum[accompaniment_index] / max(1e-12, np.max(spectrum))),
        )
        peak = float(frequencies[int(np.argmax(spectrum))])
        # 300/500 Hz 作为 220、440、660 三档的分界
        if peak < 300.0:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if peak < 500.0:
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)


def _music_frames(duration: float = 8.0) -> list[SoundscapeFrame]:
    """按 0.25 秒一帧造出带 speech / music / singing 标记的 Soundscape 序列。"""
    frames: list[SoundscapeFrame] = []
    # 四段语音区间加一段歌唱区间，其余时间当纯音乐
    speech_ranges = ((0.0, 1.1), (1.5, 2.2), (2.8, 3.7), (6.9, 7.5))
    song_range = (4.5, 6.5)
    for index in range(round(duration / 0.25)):
        start = index * 0.25
        end = start + 0.25
        center = (start + end) / 2.0
        speech = any(left <= center <= right for left, right in speech_ranges)
        song = song_range[0] <= center <= song_range[1]
        frames.append(
            SoundscapeFrame(
                start=start,
                end=end,
                family="singing" if song else "music",
                confidence=0.95,
                # 语音帧给高 speech_probability，非语音帧给 0.05 的底噪
                speech_probability=0.95 if speech else 0.05,
                events=(("Speech" if speech else "Music", 0.95),),
                scores=(
                    ("music", 0.95),
                    ("singing", 0.95 if song else 0.01),
                ),
            )
        )
    return frames
