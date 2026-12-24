"""BVR 评测 API 返回的数据模型喵。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SeparationCase:
    """单个分离评测样本：混合音频、参考轨以及可选的场景元信息喵。"""

    case_id: str  # 样本唯一标识，报告里靠它回查
    mixture: Path  # 送入分离器的混合音频路径
    references: tuple[Path, ...]  # 干净参考轨，顺序决定 assignment 的下标含义
    overlap_ratio: float | None = None  # 说话人重叠比例，可缺省
    snr_db: float | None = None  # 标注的 SNR（dB），可缺省
    metadata: dict[str, Any] | None = None  # 数据集名、subset 之类的附加信息


@dataclass(frozen=True)
class SeparationCaseResult:
    """单个样本的分离评测结果喵，SI-SDRi 才是相对混合基线的净收益。"""

    case_id: str
    reference_count: int  # 参考轨数量
    estimate_count: int  # 估计轨数量，和 reference_count 不等时靠补零对齐
    si_sdr: float  # 系统 SI-SDR 均值（dB）
    baseline_si_sdr: float  # 直接把混合当作估计时的 SI-SDR 均值（dB）
    si_sdri: float  # SI-SDR 相对基线的提升量：si_sdr - baseline_si_sdr 喵
    pesq: float | None  # 可选指标，依赖没装时为 None
    stoi: float | None  # 可选指标，依赖没装时为 None
    assignment: tuple[int, ...]  # 第 i 条参考轨对应第 assignment[i] 条估计轨
    cross_talk_db: float | None = None  # 各轨串音投影比的均值（dB）
    max_cross_talk_db: float | None = None  # 各轨串音投影比的最差值（dB）


@dataclass(frozen=True)
class SeparationReport:
    """整份分离清单的汇总报告喵。"""

    cases: tuple[SeparationCaseResult, ...]
    mean_si_sdr: float
    mean_baseline_si_sdr: float
    mean_si_sdri: float
    mean_pesq: float | None
    mean_stoi: float | None
    mean_cross_talk_db: float | None = None
    worst_cross_talk_db: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """转成可 JSON 序列化的普通 dict，才不是偷懒呢，报告输出就爱这种扁平结构。"""
        return asdict(self)


@dataclass(frozen=True)
class SpeakerTrial:
    """一条说话人验证 trial：两段音频路径加上是否为同人的标签喵。"""

    left: Path
    right: Path
    same: bool


@dataclass(frozen=True)
class SpeakerTrialScore:
    """打分后的单条 trial，路径转成字符串方便直接写进报告。"""

    left: str
    right: str
    same: bool
    score: float


@dataclass(frozen=True)
class SpeakerEvaluationReport:
    """说话人验证汇总：EER、AUC 和 minDCF 都在里面了，拿去看吧。"""

    trials: tuple[SpeakerTrialScore, ...]
    pairs: int  # trial 总数
    positives: int  # 同人 trial 数
    negatives: int  # 不同人 trial 数
    eer: float
    eer_threshold: float
    auc: float
    min_dcf: float
    min_dcf_threshold: float
    p_target: float

    def to_dict(self) -> dict[str, Any]:
        """转成普通 dict 供报告序列化喵。"""
        return asdict(self)


@dataclass(frozen=True)
class DiarizationTurn:
    """diarization 里的一段发言区间，时间是秒，speaker 是说话人标签。"""

    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        """返回区间时长 end - start，不变量是 start <= end 时结果非负。"""
        return self.end - self.start


@dataclass(frozen=True)
class DiarizationMetrics:
    """diarization 评测指标集合喵，DER/JER 都是越低越好。"""

    der: float
    jer: float
    miss_rate: float
    false_alarm_rate: float
    confusion_rate: float
    reference_speaker_count: int
    hypothesis_speaker_count: int
    collar: float
    step: float
    speaker_count_error: int = 0
    speaker_count_exact: bool = False
    track_purity: float = 0.0
    track_completeness: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """转成普通 dict 供报告序列化喵。"""
        return asdict(self)
