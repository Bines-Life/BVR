"""在 scores.json 和音频文件旁边生成一份本地试听报告网页喵。"""

import argparse
import html
import json
from pathlib import Path

# 时间类型和背景类型的中英对照表，报告里的中文标签都从这查喵。
TIMING = {
    "solo": "独白",
    "turns": "轮流说话",
    "staggered": "错开后重叠",
    "simultaneous": "同时起声",
    "quiet_overlap": "弱声插话",
}
BG = {
    "clean": "无添加背景",
    "noise": "有色噪声",
    "echo": "回声",
    "instrumental": "合成配乐",
}
LANG = {"zh": "普通话", "en": "英语"}


def player(path):
    """生成一个懒加载的 audio 播放控件，路径做 HTML 转义喵。"""
    return (
        f'<audio controls preload="none" src="{html.escape(path, quote=True)}"></audio>'
    )


def percent(rate):
    """把比例格式化成一位小数的百分数喵。"""
    return f"{rate:.1%}"


def detail(c):
    """拼出单个用例的试听卡：左边参考原声与台词，右边 BVR 输出和转写匹配结果喵。"""
    name = c["id"]
    sources = []
    for i, text in enumerate(c["reference_text"]):
        sources.append(
            f"<div><h4>说话人 {i + 1}</h4><p>{html.escape(text)}</p>{player(f'cases/{name}/ref-{i + 1}.wav')}</div>"
        )
    outputs = []
    for j, (path, text) in enumerate(
        zip(c["tracks"], c["asr_text"]["output"], strict=True)
    ):
        # 从 ASR 归属表里反查这条输出轨对上了哪个参考说话人，对不上就是额外输出。
        assigned = [i for i, k in enumerate(c["asr_assignment"]) if k == j]
        matched = f"转写匹配说话人 {assigned[0] + 1}" if assigned else "额外输出"
        outputs.append(
            f"<div><h4>输出 {j + 1} · {matched}</h4><p>{html.escape(text) or '（空转写）'}</p>{player(path)}</div>"
        )
    info = f"{LANG[c['language']]} · {TIMING[c['timing']]} · {BG[c['background']]} · {c['duration_s']:.1f} 秒"
    return (
        f'<article id="{name}"><h2>{name}</h2><p>{info}</p><p>实际 {c["count"]} 人，BVR 输出 {c["predicted"]} 条有声轨。'
        f"转写错误 {c['errors']['output']}/{c['units']}。</p><h3>输入混音</h3>{player(f'cases/{name}/mix.wav')}"
        f'<div class="columns"><section><h3>参考原声与台词</h3>{"".join(sources)}</section>'
        f"<section><h3>BVR 分轨与 Whisper 转写</h3>{''.join(outputs) or '无对白输出'}</section></div></article>"
    )


def render(root):
    """读取 scores.json，把汇总表、用例下拉框和各用例卡片灌进单页 HTML 喵。"""
    data = json.loads((root / "scores.json").read_text())
    cases = data["cases"]
    # 分组：第一行是全部用例的总计，后面按人数分组。
    groups = [
        ("全部", data["total"]),
        *[(f"{k} 人", v) for k, v in data["groups"]["count"].items()],
    ]
    rows = "".join(
        f"<tr><th>{name}</th><td>{v['count_correct']}/{v['clips']}</td><td>{percent(v['output_pi_wer'])}</td><td>{percent(v['mix_pi_wer'])}</td><td>{percent(v['source_pi_wer'])}</td></tr>"
        for name, v in groups
    )
    opts = "".join(
        f'<option value="{c["id"]}">{c["id"]} · {LANG[c["language"]]} · {TIMING[c["timing"]]} · {c["count"]} → {c["predicted"]} 轨</option>'
        for c in cases
    )
    content = "".join(detail(c) for c in cases)
    # 下面是整页模板，ROWS/OPTS/CARDS 三个占位符在写文件前替换掉喵。
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>BVR 对白盲测 · 46 段</title>
<style>*{box-sizing:border-box}body{max-width:980px;margin:0 auto;padding:28px 22px 60px;color:#172b33;background:#f6f8f7;font:16px/1.6 Inter,"PingFang SC",sans-serif}h1,h2,h3,h4{line-height:1.25}h1{font-size:clamp(26px,5vw,39px)}h2{font-size:25px}h3{font-size:17px}p{margin:7px 0 12px}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:left;border-bottom:1px solid #d9e1dd;padding:8px}.table{overflow-x:auto}select{font:inherit;padding:7px;max-width:100%}article{background:white;border:1px solid #d9e1dd;border-radius:8px;padding:18px 22px;margin:16px 0}audio{width:min(100%,360px)}.columns{display:grid;grid-template-columns:1fr 1fr;gap:24px}.columns h4{margin:15px 0 4px}.columns section>div{border-top:1px solid #dde5e0;padding:3px 0 8px}@media(max-width:650px){.columns{grid-template-columns:1fr}.table{font-size:14px}}[hidden]{display:none}</style>
<h1>BVR 对白盲测</h1><p>46 段真人朗读合成混音。BVR 只接收单声道混音，根据声音自行分轨。</p><div class="table"><table><thead><tr><th>样本</th><th>人数正确</th><th>分轨 PI-WER</th><th>混音 PI-WER</th><th>参考轨 PI-WER</th></tr></thead><tbody>ROWS</tbody></table></div><p>PI-WER 按整段最优逐人匹配，以全部参考字词为分母。中文按字、英文按词。三个条件使用相同的 Whisper large-v3 解码设置。</p><label for="pick">试听用例　</label><select id="pick">OPTS</select>CARDS
<script>const pick=document.querySelector('#pick');function show(){const key=location.hash.slice(1);if([...pick.options].some(o=>o.value===key))pick.value=key;document.querySelectorAll('audio').forEach(a=>a.pause());document.querySelectorAll('article').forEach(e=>e.hidden=e.id!==pick.value)}pick.onchange=()=>{history.replaceState(null,'','#'+pick.value);show()};window.onhashchange=show;document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true);show()</script></html>"""
    # 播放时用 hash 记录当前用例，刷新后还能回到同一张卡片喵。
    (root / "report.html").write_text(
        page.replace("ROWS", rows).replace("OPTS", opts).replace("CARDS", content)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    render(p.parse_args().root)
