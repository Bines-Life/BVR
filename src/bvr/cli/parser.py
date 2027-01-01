"""构建 BVR 命令行参数解析器，所有子命令和选项都在这棵树上喵。"""

from __future__ import annotations

import argparse

from .. import __version__
from ..asr.service import LANGUAGES
from ..config import SPEAKER_MODELS
from ..decomposer.config import SINGLE_MODES
from ..speaker_clustering import SPEAKER_COUNT_MODES
from ._trials import trial_probability
from .common import _add_context_options, _add_runtime_options
from .decompose import _cmd_decompose
from .diarize import _cmd_diarize
from .evaluate import (
    _cmd_evaluate_asr,
    _cmd_evaluate_diarization,
    _cmd_evaluate_separation,
    _cmd_evaluate_speaker,
    _cmd_evaluate_stems,
    _cmd_evaluate_wsj0mix,
)
from .gui import _cmd_gui
from .models import _cmd_analyze, _cmd_models
from .profiles import _cmd_profiles
from .transcribe import _cmd_transcribe
from .voiceprint import (
    _cmd_calibrate,
    _cmd_enroll,
    _cmd_identify,
    _cmd_verify,
)


def build_parser() -> argparse.ArgumentParser:
    """返回配置好的顶层解析器；每个子命令通过 `set_defaults(func=...)` 绑定处理函数喵。"""
    parser = argparse.ArgumentParser(
        prog="bvr",
        description="本地音频多轨分解与声纹识别：时间线、说话人轨、音乐与环境轨",
    )
    parser.add_argument("--version", action="version", version=f"BVR {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # gui：懒加载桌面窗口，不安装 GUI 依赖时也不会影响其他子命令。
    gui = subparsers.add_parser("gui", help="打开多轨试听窗口")
    gui.add_argument("path", nargs="?", help="音频文件、工程目录或 timeline.json")
    gui.add_argument("--models-dir", metavar="DIR", help="本地模型缓存目录")
    gui.set_defaults(func=_cmd_gui)

    # models：二级子命令 status / download，互斥选择下载范围。
    models = subparsers.add_parser("models", help="查看或下载并校验 ONNX 模型")
    models_sub = models.add_subparsers(dest="models_command", required=True)
    status = models_sub.add_parser("status")
    status.add_argument("--models-dir", metavar="DIR")
    status.add_argument("--json", action="store_true")
    status.set_defaults(func=_cmd_models)
    download = models_sub.add_parser("download")
    download.add_argument("--models-dir", metavar="DIR")
    download.add_argument("--no-denoiser", action="store_true")
    download.add_argument("--no-semantic", action="store_true")
    download.add_argument(
        "--titanet", action="store_true", help="同时下载 NVIDIA TitaNet-Large 声纹模型"
    )
    selection = download.add_mutually_exclusive_group()
    selection.add_argument(
        "--asr-only", action="store_true", help="只下载语音转写所需模型"
    )
    selection.add_argument(
        "--voiceprint-only",
        action="store_true",
        help="只下载声纹验证所需模型，不下载日志/目标人声提取/音乐分离模型",
    )
    download.add_argument(
        "--cinematic-vocals", action="store_true", help="另行下载影视歌声复核模型"
    )
    download.add_argument("--json", action="store_true")
    download.set_defaults(func=_cmd_models)

    transcribe = subparsers.add_parser(
        "transcribe", help="转写音频或生成逐轨字幕时间线"
    )
    transcribe.add_argument("source", help="音频文件、BVR 工程目录或 timeline.json")
    transcribe.add_argument("--models-dir", metavar="DIR")
    transcribe.add_argument("--offline", action="store_true", help="禁止自动下载模型")
    transcribe.add_argument("--language", choices=LANGUAGES, default="auto")
    transcribe.add_argument("--threads", type=int, default=4, help="CPU 推理线程数")
    transcribe.add_argument(
        "--quiet-vad",
        action="store_true",
        help="仅单音频，尝试检出整体偏轻的对白，可能误识别机械噪声",
    )
    transcribe.add_argument(
        "--reduce-echo",
        action="store_true",
        help="仅单音频，尝试在识别前减弱固定延时的回声，可能误伤复读",
    )
    transcribe.add_argument(
        "--no-itn",
        action="store_true",
        help="关闭 ITN 文本规范化与标点，保留模型原始文本（默认开启 ITN）",
    )
    transcribe.add_argument(
        "--json", action="store_true", help="将完整转写结果打印为 JSON"
    )
    transcribe.add_argument(
        "--progress", action="store_true", help="在 stderr 显示实时处理进度"
    )
    transcribe.set_defaults(func=_cmd_transcribe)

    analyze = subparsers.add_parser("analyze", help="检查人声、环境音污染和质量")
    analyze.add_argument("audio")
    analyze.add_argument("--json", action="store_true")
    _add_runtime_options(analyze)
    analyze.set_defaults(func=_cmd_analyze)

    # decompose：选项最多的一项，默认值同时也是分解配置的默认阈值。
    decompose = subparsers.add_parser(
        "decompose", help="把混合音频分解为带标签、时间对齐的多轨工程"
    )
    decompose.add_argument("audio")
    decompose.add_argument(
        "--recover-dialogue-gaps",
        action="store_true",
        help="实验性复核：从背景中补回已有说话人轨上可验证的有声音节（人数未知时）",
    )
    decompose.add_argument(
        "--cinematic-vocals",
        action="store_true",
        help="复核配乐中被对白盖住的歌声（需可选模型）",
    )
    decompose.add_argument("--out", required=True, help="输出项目目录")
    decompose.add_argument(
        "--gallery", metavar="DB", help="可选声纹库，用于给已注册说话人命名"
    )
    decompose.add_argument("--models-dir", metavar="DIR", help="本地模型缓存目录")
    decompose.add_argument(
        "--gallery-guided",
        action="store_true",
        help="用声纹库复核并恢复常规路由漏掉的说话人轨道",
    )
    decompose.add_argument(
        "--num-speakers", type=int, default=-1, help="已知说话人数；未知时使用 -1"
    )
    decompose.add_argument("--max-speakers", type=int, default=8)
    decompose.add_argument(
        "--diarization-batch-size",
        type=int,
        default=1,
        metavar="N",
        help="adaptive 日志分段模型每次推理的窗口数；默认 1，增大可提速但占用更多内存",
    )
    decompose.add_argument("--cluster-threshold", type=float, default=0.5)
    decompose.add_argument(
        "--speaker-count-mode",
        choices=SPEAKER_COUNT_MODES,
        default="adaptive",
        help="adaptive 自动估计说话人数；threshold 沿用固定阈值",
    )
    decompose.add_argument("--min-speaker-eigengap", type=float, default=0.01)
    decompose.add_argument(
        "--diarization-boundary-padding",
        type=float,
        default=0.25,
        metavar="SECONDS",
        help="向相邻空白扩展说话人边界的时长；0 关闭（默认 0.25 秒）",
    )
    decompose.add_argument(
        "--music-first-speaker-similarity",
        type=float,
        default=0.50,
        metavar="SCORE",
        help="音乐优先模式下归并同一说话人话轮的声纹余弦阈值（默认 0.50）",
    )
    decompose.add_argument(
        "--voiceprint-model",
        choices=SPEAKER_MODELS,
        default="eres2net_base",
    )
    decompose.add_argument(
        "--diarization-embedding",
        choices=["campplus", "eres2net_base"],
        default="eres2net_base",
    )
    decompose.add_argument(
        "--identity-review",
        choices=("auto", "on", "off"),
        default="auto",
        help="匿名话轮分组与末端复核。auto 仅用缓存双模型，on 要求模型就绪，off 关闭",
    )
    decompose.add_argument("--no-diarization", action="store_true")
    decompose.add_argument("--no-target-extraction", action="store_true")
    decompose.add_argument(
        "--no-blind-separation",
        action="store_true",
        help=(
            "关闭 SepFormer-Libri3Mix 盲分离。单人录音可配合 --single speech "
            "--num-speakers 1 --no-diarization --no-target-extraction 按语音活动裁切"
        ),
    )
    decompose.add_argument(
        "--continuous-sepformer-stems",
        action="store_true",
        help="保留 SepFormer 完整连续 stem，不做 VAD/串音遮罩（适合混响和噪声）",
    )
    decompose.add_argument(
        "--refine-crowded-speech",
        action="store_true",
        help="短单声道对白仍混有多人时，额外搜索并核验四至五人；较慢，无需指定人数",
    )
    decompose.add_argument(
        "--separator-device",
        choices=("cpu", "mps"),
        default="cpu",
        help="仅为 SepFormer 指定设备；mps 使用 Apple Silicon GPU，CPU 为兼容默认值",
    )
    decompose.add_argument("--no-blind-speakers", action="store_true")
    decompose.add_argument(
        "--no-music",
        action="store_true",
        help="关闭伴奏和歌声分离，不能与 --single vocal 或 --single remix 一起使用",
    )
    decompose.add_argument(
        "--no-events",
        action="store_true",
        help="关闭动物和环境事件轨，音乐分离仍需 AudioSet 标签模型。remix 模式不支持此选项",
    )
    decompose.add_argument(
        "--single",
        choices=SINGLE_MODES,
        default="all",
        help="speech 仅对白及残差；vocal 仅歌声；all 为传统多视图工程；remix 导出可相加的对白、歌声、伴奏及剩余背景（需 BandIt 模型）",
    )
    _add_context_options(decompose)
    decompose.add_argument(
        "--no-extraction-consistency",
        action="store_true",
        help="关闭提取轨与声纹簇原型的一致性检查",
    )
    decompose.add_argument(
        "--no-background-reduction",
        action="store_true",
        help="关闭常规分轨前的持续背景降噪",
    )
    decompose.add_argument(
        "--no-crosstalk-gating",
        action="store_true",
        help="关闭按片段剔除低一致性串音区域的保护",
    )
    decompose.add_argument("--offline", action="store_true")
    decompose.add_argument("--threads", type=int, default=None)
    decompose.add_argument("--overwrite", action="store_true")
    decompose.add_argument("--json", action="store_true")
    decompose.add_argument(
        "--progress", action="store_true", help="在 stderr 显示实时处理进度"
    )
    decompose.set_defaults(func=_cmd_decompose)

    diarize = subparsers.add_parser("diarize", help="只运行说话人日志并输出 RTTM")
    diarize.add_argument("audio")
    diarize.add_argument(
        "--rttm", metavar="FILE", help="新建 RTTM 文件，目标已存在则退出"
    )
    diarize.add_argument("--num-speakers", type=int, default=-1)
    diarize.add_argument("--cluster-threshold", type=float, default=0.5)
    diarize.add_argument(
        "--speaker-count-mode",
        choices=SPEAKER_COUNT_MODES,
        default="adaptive",
    )
    diarize.add_argument("--min-speaker-eigengap", type=float, default=0.01)
    diarize.add_argument("--max-speakers", type=int, default=8)
    diarize.add_argument(
        "--diarization-batch-size",
        type=int,
        default=1,
        metavar="N",
        help="adaptive 日志分段模型每次推理的窗口数；默认 1，增大可提速但占用更多内存",
    )
    diarize.add_argument(
        "--boundary-padding",
        type=float,
        default=0.25,
        metavar="SECONDS",
        help="向相邻空白扩展说话人边界的时长；0 关闭（默认 0.25 秒）",
    )
    diarize.add_argument(
        "--embedding",
        choices=["campplus", "eres2net_base"],
        default="eres2net_base",
        help="日志聚类使用的说话人嵌入模型",
    )
    diarize.add_argument("--models-dir", metavar="DIR")
    diarize.add_argument("--offline", action="store_true")
    diarize.add_argument("--threads", type=int, default=None)
    diarize.add_argument("--json", action="store_true")
    diarize.set_defaults(func=_cmd_diarize)

    # evaluate：挂载不同的评测子命令，结果大多可写成 JSON。
    evaluate = subparsers.add_parser(
        "evaluate", help="运行分离、声纹 trial、日志等可复现评测"
    )
    evaluate_sub = evaluate.add_subparsers(dest="evaluate_command", required=True)
    asr_eval = evaluate_sub.add_parser("asr", help="对照逐人参考文本计算转写错误率")
    asr_eval.add_argument(
        "--reference", required=True, help="参考 ID 到文本的 JSON 对象"
    )
    asr_eval.add_argument(
        "--hypothesis",
        required=True,
        help="工程目录、timeline.asr.json 或单音频转写 JSON",
    )
    asr_eval.add_argument(
        "--unit",
        choices=("mixed", "char", "word"),
        default="mixed",
        help="默认中日韩文字按字、英文按词；char 按字，word 按词",
    )
    asr_eval.add_argument(
        "--assignment",
        metavar="JSON",
        help="指定参考 ID 到字幕 track_id 的 JSON 配对文件，未配对的文字算漏字或多字",
    )
    asr_eval.add_argument("--out", metavar="JSON")
    asr_eval.add_argument("--json", action="store_true")
    asr_eval.set_defaults(func=_cmd_evaluate_asr)

    stems = evaluate_sub.add_parser("stems", help="用对齐的干声参考检查已有工程的分轨")
    stems.add_argument("project", help="含 timeline.json 的工程目录")
    stems.add_argument("--references", required=True, nargs="+", metavar="AUDIO")
    stems.add_argument("--out", metavar="JSON", help="新建评测报告，不覆盖已有文件")
    stems.set_defaults(func=_cmd_evaluate_stems)
    wsj = evaluate_sub.add_parser(
        "wsj0mix", help="用固定人数的 WSJ0-Mix 基准模型导出匿名分轨"
    )
    wsj.add_argument("mixture", help="输入混音")
    wsj.add_argument("output", help="输出工程目录")
    wsj.add_argument(
        "--sources", choices=(2, 3), type=int, required=True, help="已知说话人数"
    )
    wsj.add_argument(
        "--checkpoint", metavar="DIR", help="从本地目录加载固定版本的检查点"
    )
    wsj.set_defaults(func=_cmd_evaluate_wsj0mix)
    separation = evaluate_sub.add_parser(
        "separation", help="评估带干净参考轨的 Libri2Mix 风格分离清单"
    )
    source = separation.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", help="JSONL: id, mixture, references")
    source.add_argument("--librimix-root", help="标准 LibriMix/SparseLibriMix 根目录")
    separation.add_argument("--subset", default="test")
    separation.add_argument("--mode", default="min")
    separation.add_argument("--limit", type=int, default=None)
    separation.add_argument("--no-audio-metrics", action="store_true")
    separation.add_argument("--models-dir", metavar="DIR")
    separation.add_argument("--offline", action="store_true")
    separation.add_argument("--threads", type=int, default=None)
    separation.add_argument(
        "--out", metavar="JSON", help="新建评测报告，不覆盖已有文件"
    )
    separation.add_argument("--json", action="store_true")
    separation.set_defaults(func=_cmd_evaluate_separation)

    speaker_eval = evaluate_sub.add_parser(
        "speaker", help="用 VoxCeleb/CN-Celeb 风格 trial 列表计算 EER/minDCF"
    )
    speaker_eval.add_argument("trials", help="trial 列表：file1 file2 label")
    speaker_eval.add_argument("--root", help="相对音频路径的数据集根目录")
    speaker_eval.add_argument("--limit", type=int, default=None)
    speaker_eval.add_argument("--p-target", type=trial_probability, default=0.01)
    speaker_eval.add_argument(
        "--embedding-model",
        choices=SPEAKER_MODELS,
        default="eres2net_base",
    )
    speaker_eval.add_argument("--models-dir", metavar="DIR")
    speaker_eval.add_argument("--offline", action="store_true")
    speaker_eval.add_argument("--threads", type=int, default=None)
    _add_context_options(speaker_eval)
    speaker_eval.add_argument(
        "--room-responses",
        metavar="DIR",
        help="对唯一语音按排序后循环施加目录内 RIR，评测完整 BVR 链路的混响鲁棒性",
    )
    speaker_eval.add_argument(
        "--allow-rejections",
        action="store_true",
        help="跳过门控拒绝的语音及涉及它们的 trial，并在报告记录覆盖率",
    )
    speaker_eval.add_argument(
        "--out", metavar="JSON", help="新建评测报告，不覆盖已有文件"
    )
    speaker_eval.add_argument("--json", action="store_true")
    speaker_eval.set_defaults(func=_cmd_evaluate_speaker)

    diarization = evaluate_sub.add_parser(
        "diarization", help="用 RTTM 或 timeline.json 计算 DER/JER"
    )
    diarization.add_argument("--reference", required=True, help="参考 RTTM")
    hypothesis = diarization.add_mutually_exclusive_group(required=True)
    hypothesis.add_argument("--hypothesis", help="系统 RTTM")
    hypothesis.add_argument("--timeline", help="bvr decompose 生成的 timeline.json")
    diarization.add_argument("--step", type=float, default=0.01)
    diarization.add_argument("--collar", type=float, default=0.0)
    diarization.add_argument("--ignore-overlap", action="store_true")
    diarization.add_argument(
        "--out", metavar="JSON", help="新建评测报告，不覆盖已有文件"
    )
    diarization.add_argument("--json", action="store_true")
    diarization.set_defaults(func=_cmd_evaluate_diarization)

    # 声纹库相关：enroll / identify / verify 共用 `--add_runtime_options`。
    enroll = subparsers.add_parser("enroll", help="注册说话人声纹")
    enroll.add_argument("speaker")
    enroll.add_argument("audio", nargs="+")
    enroll.add_argument("--name", help="显示名称")
    enroll.add_argument("--replace", action="store_true")
    enroll.add_argument("--threshold", type=float, default=None)
    enroll.add_argument("--json", action="store_true")
    _add_runtime_options(enroll)
    enroll.set_defaults(func=_cmd_enroll)

    identify = subparsers.add_parser("identify", help="从声纹库辨认说话人（开放集）")
    identify.add_argument("audio")
    identify.add_argument("--top-k", type=int, default=None)
    identify.add_argument("--threshold", type=float, default=None)
    identify.add_argument("--json", action="store_true")
    _add_runtime_options(identify)
    identify.set_defaults(func=_cmd_identify)

    verify = subparsers.add_parser("verify", help="验证音频是否属于指定说话人")
    verify.add_argument("speaker")
    verify.add_argument("audio")
    verify.add_argument("--threshold", type=float, default=None)
    verify.add_argument("--json", action="store_true")
    _add_runtime_options(verify)
    verify.set_defaults(func=_cmd_verify)

    # profiles：五个二级子命令共用同一个 `_cmd_profiles`，由 `profiles_command` 区分。
    profiles = subparsers.add_parser("profiles", help="管理已注册说话人")
    profiles_sub = profiles.add_subparsers(dest="profiles_command", required=True)
    profile_list = profiles_sub.add_parser("list")
    profile_list.add_argument("--json", action="store_true")
    _add_runtime_options(profile_list)
    profile_list.set_defaults(func=_cmd_profiles)
    profile_calibrate = profiles_sub.add_parser(
        "calibrate", help="用留一说话人试验校准整库阈值"
    )
    profile_calibrate.add_argument("--target-far", type=float, default=0.05)
    action = profile_calibrate.add_mutually_exclusive_group()
    action.add_argument("--apply", action="store_true", help="保存到当前声纹库")
    action.add_argument("--reset", action="store_true", help="清除整库校准阈值")
    profile_calibrate.add_argument("--json", action="store_true")
    _add_runtime_options(profile_calibrate)
    profile_calibrate.set_defaults(func=_cmd_profiles)
    profile_remove = profiles_sub.add_parser("remove")
    profile_remove.add_argument("speaker")
    profile_remove.add_argument("--json", action="store_true")
    _add_runtime_options(profile_remove)
    profile_remove.set_defaults(func=_cmd_profiles)
    profile_rename = profiles_sub.add_parser("rename")
    profile_rename.add_argument("speaker")
    profile_rename.add_argument("name")
    profile_rename.add_argument("--json", action="store_true")
    _add_runtime_options(profile_rename)
    profile_rename.set_defaults(func=_cmd_profiles)
    profile_threshold = profiles_sub.add_parser("threshold")
    profile_threshold.add_argument("speaker")
    profile_threshold.add_argument("value", help="0–1 的阈值，或 default")
    profile_threshold.add_argument("--json", action="store_true")
    _add_runtime_options(profile_threshold)
    profile_threshold.set_defaults(func=_cmd_profiles)

    # calibrate：用带标签配对直接校准，不写入声纹库，只输出报告。
    calibrate = subparsers.add_parser(
        "calibrate", help="用带标签的同人/不同人配对校准阈值"
    )
    calibrate.add_argument("pairs", help="CSV: file_a,file_b,same")
    calibrate.add_argument("--target-far", type=trial_probability, default=0.01)
    calibrate.add_argument("--json", action="store_true")
    _add_runtime_options(calibrate)
    calibrate.set_defaults(func=_cmd_calibrate)

    return parser
