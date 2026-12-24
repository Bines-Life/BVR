"""生成可以在浏览器里直接试听的对照报告，普通声纹组和相似声纹组并排看喵。"""

import argparse
import html
import json
from pathlib import Path

LANG = {"zh": "普通话", "en": "英语"}
CONDITION = {"ordinary": "普通声纹对照", "similar": "相似声纹"}


def panel(case, record):
    """渲染一个条件的试听面板：音轨下拉框、话轮表和声纹匹配依据喵。"""
    esc = html.escape
    assign = record["assignment"]
    title = CONDITION[case["condition"]]
    paths = [(f"cases/{case['id']}/mix.wav", "输入混音")]
    for j, p in enumerate(record["tracks"], 1):
        paths.append((p, f"BVR 输出轨 {j}"))
    for sp in case["speakers"]:
        paths.append(
            (f"cases/{case['id']}/{sp['reference']}", f"参考原声 {sp['role']}")
        )
    options = "".join(
        f'<option value="{esc(p, quote=True)}">{label}</option>' for p, label in paths
    )
    rows = []
    seen = set()
    for i, t in enumerate(assign["turns"], 1):
        owner = t["owner"]
        # correct 为真亮绿色，否则标红；同一个人再次发言时在角色字母后加“再发言”喵。
        style = "ok" if t["correct"] else "miss"
        state = (
            "无主轨"
            if owner is None
            else f"轨 {owner + 1}" + (" ✓" if t["correct"] else " · 错轨")
        )
        role = t["role"]
        label = f"{role} 再发言" if role in seen else role
        seen.add(role)
        sentence = esc(
            t["text"].replace(" ", "")
            if case["language"] == "zh"
            else t["text"].capitalize()
        )
        start = t["start"] / 16000
        end = t["end"] / 16000
        rows.append(
            f'<tr><td><button class="turn" data-start="{start}" data-end="{end}" aria-label="播放第 {i} 轮">▶ {start:.1f}s</button></td><th>{label}</th><td>{sentence}</td><td class="{style}">{state}</td></tr>'
        )
    # 把每对说话人的校准百分位与实测余弦拼成小表，两列顺序固定为 CAM++ / WeSpeaker 喵。
    fingerprints = []
    for p in case["pairs"]:
        rank = p["selection_percentile"]
        v = p["test_cosine"]
        fingerprints.append(
            f"<tr><th>{p['roles']}</th><td>{rank['camp']:.0%} / {rank['wespeaker']:.0%}</td><td>{v['camp']:.2f} / {v['wespeaker']:.2f}</td></tr>"
        )
    rolemap = "　".join(
        f"{role} → " + ("无匹配" if j is None else f"轨 {j + 1}")
        for role, j in assign["mapping"].items()
    )
    return f'''<section class="panel"><h3>{title}</h3><p class="metrics">{record["predicted"]} 条输出轨　·　{assign["correct_turns"]}/{len(assign["turns"])} 轮归对</p>
<label>音轨 <select class="track">{options}</select></label><audio controls preload="none" src="{paths[0][0]}"></audio>
<table class="turns"><thead><tr><th>试听</th><th>说话人</th><th>参考原文</th><th>主输出轨</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<details><summary>查看匹配与声纹依据</summary><p>{rolemap}</p><table><thead><tr><th>说话人对</th><th>校准百分位</th><th>实测句余弦</th></tr></thead>{"".join(fingerprints)}</table><small>两列均按 CAM++ / WeSpeaker 排列。百分位在同语种候选中计算。</small></details></section>'''


def render(root):
    """读取清单和分数，每个 family 生成四张面板对应的两张对照卡（普通组与相似组）喵。"""
    manifest = json.loads((root / "manifest.json").read_text())
    base = json.loads((root / "scores.json").read_text())
    records = {c["id"]: c for c in base["cases"]}
    groups = {}
    for c in manifest["cases"]:
        groups.setdefault(c["family"], {})[c["condition"]] = c
    options = []
    cards = []
    for family, g in groups.items():
        c = g["similar"]
        name = f"{LANG[c['language']]} · {c['count']} 人 · " + (
            "三人两两相似" if len(c["pairs"]) == 3 else "A/B 对照"
        )
        options.append(f'<option value="{family}">{name}</option>')
        cards.append(
            f'<article id="{family}"><h2>{name}</h2><p class="sequence" aria-label="发言顺序">{" → ".join(c["sequence"])}</p><div class="panels">'
            + "".join(panel(g[k], records[g[k]["id"]]) for k in ("ordinary", "similar"))
            + "</div></article>"
        )
    summary = []
    # 汇总表只对比两种条件：ordinary 与 similar 喵。
    for key, title in CONDITION.items():
        g = base["groups"]["condition"][key]
        summary.append(
            f"<tr><th>{title}</th><td>{g['count_correct']}/{g['clips']}</td><td>{g['correct_turns']}/{g['turns']}</td><td>{g['both_turns_correct']}/{g['speakers']}</td><td>{g['output_pi_wer']:.1%}</td></tr>"
        )
    # 页面里的脚本负责切换对照卡，并让点击话轮按钮时只播放对应时间段喵。
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BVR · 多人轮流发言</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f4f6f4;color:#182e29;font:16px/1.55 Inter,"PingFang SC",sans-serif}main{max-width:1280px;padding:28px clamp(16px,3vw,46px) 64px;margin:auto}h1{font-size:clamp(28px,4vw,44px);margin:0 0 8px}h2{font-size:23px;margin:26px 0 4px}h3{font-size:20px;margin:0}p{margin:5px 0 12px}table{width:100%;border-collapse:collapse;text-align:left}th,td{border-bottom:1px solid #d5dfd9;padding:7px 8px;vertical-align:top}.overview{max-width:930px;overflow:auto}.overview table{background:white}.chooser{display:block;margin:20px 0 4px}select,button{font:inherit}select{padding:5px 8px;max-width:100%}.sequence{color:#40564b;letter-spacing:.04em}.panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.panel{background:white;padding:17px;border:1px solid #d1dbd5;border-radius:10px}.metrics{color:#455e52;margin:3px 0 12px}audio{display:block;width:100%;margin:8px 0 10px}.turns{font-size:14px}.turns th,.turns td{padding:8px 4px}.turns td:first-child,.turns td:last-child,.turns th{white-space:nowrap}.turn{border:0;border-radius:5px;background:#e5f1eb;color:#174b35;padding:4px 5px;cursor:pointer;font-size:13px}.ok{color:#17573b}.miss{color:#933c27}details{margin-top:14px;font-size:14px}summary{cursor:pointer}details p{margin:8px 0}small{color:#526359}[hidden]{display:none}@media(max-width:850px){.panels{grid-template-columns:1fr}.overview th,.overview td{font-size:14px}.panel{padding:13px}}</style><main>
<h1>多人轮流发言</h1><p>20 段真人朗读拼接成 10 组对照。每人发言两次，组内两段的发言顺序和起点相同。</p>
<div class="overview"><table><thead><tr><th>条件</th><th>人数正确</th><th>归对话轮</th><th>两轮均归对的人</th><th>分轨 PI-WER ↓</th></tr></thead><tbody>SUMMARY</tbody></table></div>
<p><small>每段只做一次说话人与输出轨的匹配。某轨须在该轮超过一半的有效帧中清晰占优，才能成为主轨。</small></p>
<label class="chooser">选择对照　<select id="pair">OPTIONS</select></label><p><small>选择音轨后，点击话轮的时间即可试听这一句。</small></p>CARDS</main>
<script>
const picker=document.getElementById('pair');const players=[...document.querySelectorAll('audio')];
function show(){const id=location.hash.slice(1);if([...picker.options].some(o=>o.value===id))picker.value=id;players.forEach(a=>a.pause());document.querySelectorAll('article').forEach(e=>e.hidden=e.id!==picker.value)}
picker.addEventListener('change',()=>{history.replaceState(null,'','#'+picker.value);show()});window.addEventListener('hashchange',show);show();
for(const panel of document.querySelectorAll('.panel')){const a=panel.querySelector('audio');const track=panel.querySelector('.track');let stopAt=null;let generation=0;
track.onchange=()=>{generation++;a.pause();stopAt=null;a.src=track.value;a.load()};a.addEventListener('play',()=>players.forEach(p=>{if(p!==a)p.pause()}));a.addEventListener('timeupdate',()=>{if(stopAt!==null&&a.currentTime>=stopAt){a.pause();stopAt=null}});
for(const btn of panel.querySelectorAll('.turn'))btn.onclick=()=>{const current=++generation;stopAt=Number(btn.dataset.end);const seek=()=>{if(generation===current)a.currentTime=Number(btn.dataset.start)};if(a.readyState>=1)seek();else a.addEventListener('loadedmetadata',seek,{once:true});a.play().catch(()=>{})}}
</script></html>"""
    (root / "report.html").write_text(
        page.replace("SUMMARY", "".join(summary))
        .replace("OPTIONS", "".join(options))
        .replace("CARDS", "".join(cards))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    render(p.parse_args().root)
