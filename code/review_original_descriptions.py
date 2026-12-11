"""Review page for the perception check on the ORIGINAL videos: per video, the video itself, what it shows (the judge's
gold), and every model's description with its judge score (0-100); at the top of each study, the description
prompt the models got (as stored with the runs) and the judge's prompt.

Gesture: descriptions_versions/original (test_gesture_omni.py --task describe), scores from the versions judgments.
Animation: the pure-video v5 descriptions and judgments (the ones judge_version_descriptions.py reuses for original).
Only the clear-control videos (the ones in the versions judgments). Videos are linked relatively, so open the page from
the repo. Output: results/sanity_checks/original_descriptions_review.html
"""
import ast
import html
import json
import re
from pathlib import Path

import pandas as pd

from plot_model_barcharts import model_sort_key
from judge_descriptions import JUDGE_PROMPT
from judge_gesture_slots import OUTPUT as SLOTS_OUTPUT, PROMPT as SLOTS_PROMPT
from judge_version_descriptions import GESTURE_JUDGE_PROMPT, JUDGE_MODEL
from plot_sanity_by_type import TYPES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "sanity_checks" / "original_descriptions_review.html"
REFS = json.load(open(ROOT / "processed" / "perception_judge_references.json", encoding="utf-8"))


def stem(path):
    return Path(str(path).replace("\\", "/")).stem


def prompt_text(messages):
    """The stored chat (a list of messages, or one message's content parts) as plain text; the video is [VIDEO]."""
    messages = ast.literal_eval(messages) if isinstance(messages, str) else messages
    if messages and "role" not in messages[0]:
        messages = [{"role": "user", "content": messages}]
    lines = []
    for message in messages:
        content = message["content"]
        parts = [content] if isinstance(content, str) else \
            ["[VIDEO]" if part.get("type") == "video" else part.get("text", "") for part in content]
        lines.append(f"{message['role'].upper()}:\n" + "\n".join(p for p in parts if p.strip()))
    return "\n\n".join(lines)


def gesture():
    judged = pd.read_json(ROOT / "results/gesture/perception/judgments/versions/description_judgments.jsonl", lines=True)
    scores = judged[judged.version == "original"].set_index(["model", "video"]).score
    slots = {}  # per-gesture judge (judge_gesture_slots.py), if run
    if SLOTS_OUTPUT.exists():
        slots = {(r["model"], r["video"]): f"words {r['words']} · gestures {' / '.join(map(str, r['gestures']))}"
                 for r in map(json.loads, SLOTS_OUTPUT.open(encoding="utf-8"))}
    rows = []
    for path in sorted((ROOT / "results/gesture/perception/descriptions_versions/original").glob("*.jsonl")):
        fp8 = "-fp8" in path.name
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if "response" not in r:  # failed run (error row)
                continue
            model, video = r["model"] + ("-FP8" if fp8 else ""), stem(r["source_video"])
            rows.append(dict(model=model, video=video, response=r["response"], score=scores.get((model, video)),
                             slots=slots.get((model, video)), prompt=prompt_text(r["conversation"]), gold=REFS["gesture"]["original"].get(video)))
    videos = sorted(set(judged.video))  # Iconicity was never described
    return pd.DataFrame(rows).drop_duplicates(["model", "video"], keep="last"), videos, \
        lambda v: f"../../materials/gestures/OSF Stimuli Anonymized/{v}.mp4", \
        [("Overall judge", GESTURE_JUDGE_PROMPT), ("Per-gesture judge (scores in the grey line under each model)", SLOTS_PROMPT)]


def animation():
    v5 = pd.read_json(ROOT / "results/animation/perception/judgments/v5/description_judgments_v5.jsonl", lines=True)
    v5 = v5[v5.input_mode == "pure-video"].drop_duplicates(["model", "source_video"], keep="last")
    prompts = {}  # (model, video) -> the description prompt stored with the run
    for path in set(v5.description_file):
        for line in open(ROOT / path.replace("\\", "/"), encoding="utf-8"):
            r = json.loads(line)
            prompts[r["model"], stem(r["source_video"])] = prompt_text(r["content"])
    frame = pd.DataFrame(dict(model=v5.model, video=v5.source_video.map(stem), response=v5.model_response, gold=v5.gold,
                              score=v5.judgment_json.map(lambda j: j.get("overall_score") if isinstance(j, dict) else None)))
    frame["prompt"] = [prompts.get(key) for key in zip(frame.model, frame.video)]
    judged = pd.read_json(ROOT / "results/animation/perception/judgments/versions/description_judgments.jsonl", lines=True)
    return frame, sorted(set(judged.video)), lambda v: f"../../materials/animations/{v}.m4v", [("Judge", JUDGE_PROMPT)]


def type_order(video):
    kind = re.match(r"[A-Za-z]+", video)[0]
    return list(TYPES).index(kind), video


def colour(score):
    if score is None or pd.isna(score):
        return "#999"
    return "#2e7d32" if score >= 70 else "#ef6c00" if score >= 40 else "#c62828"


def prompt_section(study, frame, judge_prompts):
    """The description prompt(s) the models got (as stored with the runs; one block per distinct prompt) and the
    judge's prompt template."""
    blocks = "".join(
        f'<h3>Description prompt given to: {html.escape(", ".join(m.split("/")[-1] for m in sorted(group.model.unique(), key=model_sort_key)))}</h3>'
        f'<pre class="gold">{html.escape(prompt)}</pre>' for prompt, group in frame.dropna(subset=["prompt"]).groupby("prompt"))
    judges = "".join(
        f'<h3>{title} prompt ({JUDGE_MODEL}, temperature 0)</h3><pre class="gold">' + html.escape(
            template.replace("{gold}", "{gold}  <- the 'What the video shows' box of each video")
            .replace("{model_response}", "{model_response}  <- the model's description")
            .replace("{slots}", "{slots}  <- one line per gesture: the words before it and what it depicts")
            .replace("{format}", "gesture 1: <score>  (one line per gesture)")) + "</pre>"
        for title, template in judge_prompts)
    return (f'<section data-study="{study}" data-type="all"><h2>{study.capitalize()}: prompts</h2><div class="row">'
            f'<div class="half">{blocks}</div><div class="half">{judges}</div></div></section>')


def section(study, frame, videos, src, judge_prompts):
    parts = [prompt_section(study, frame, judge_prompts)]
    for video in sorted(videos, key=type_order):
        rows = frame[frame.video == video]
        rows = rows.iloc[sorted(range(len(rows)), key=lambda i: model_sort_key(rows.model.iloc[i]))]
        scored = rows.score.dropna()
        mean = f"mean {scored.mean():.0f}" if len(scored) else "not judged"
        cells = "".join(
            f'<div class="resp"><div class="head"><b>{html.escape(r.model.split("/")[-1])}</b>'
            f'<span class="score" style="background:{colour(r.score)}">'
            f'{"–" if r.score is None or pd.isna(r.score) else int(r.score)}</span></div>'
            + (f'<div class="slots">per-gesture judge: {html.escape(r.slots)}</div>' if isinstance(getattr(r, "slots", None), str) else "")
            +             f'<pre>{html.escape(str(r.response))}</pre></div>' for r in rows.itertuples())
        gold = next((g for g in rows.gold if isinstance(g, str)), "(no gold description)")  # as the judge saw it
        parts.append(f'<section data-study="{study}" data-type="{re.match(r"[A-Za-z]+", video)[0]}">'
                     f'<h2>{html.escape(video)} <small>{mean}</small></h2><div class="row">'
                     f'<div class="left"><video controls preload="metadata" src="{html.escape(src(video))}"></video>'
                     f'<h3>What the video shows (judge gold)</h3><pre class="gold">{html.escape(gold)}</pre></div>'
                     f'<div class="right">{cells}</div></div></section>')
    return "".join(parts)


def main():
    body = section("gesture", *gesture()) + section("animation", *animation())
    options = "".join(f'<option value="{k}">{v}</option>' for k, v in TYPES.items())
    OUT.write_text(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Original-video descriptions</title><style>
body{{font:14px system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}}
.bar{{position:sticky;top:0;background:#fafafa;padding:8px 0;border-bottom:1px solid #ddd;z-index:1}}
section{{background:#fff;border:1px solid #ddd;border-radius:8px;margin:14px 0;padding:10px 14px}}
h2{{font-size:16px;margin:4px 0 8px}} h2 small{{color:#666;font-weight:normal}} h3{{font-size:13px;margin:10px 0 4px}}
.row{{display:flex;gap:16px}} .left{{flex:0 0 420px}} .right{{flex:1;display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:8px}}
video{{width:420px;background:#000;border-radius:4px}}
pre{{white-space:pre-wrap;margin:0;font:12.5px/1.4 system-ui,sans-serif;max-height:260px;overflow:auto}}
.half{{flex:1;min-width:0}}
.gold{{background:#f3f6fb;padding:8px;border-radius:4px;max-height:none}}
.resp{{border:1px solid #e3e3e3;border-radius:6px;padding:6px 8px}} .head{{display:flex;justify-content:space-between;margin-bottom:4px}}
.slots{{color:#555;background:#f1f1f1;border-radius:4px;padding:1px 6px;margin-bottom:4px;font-size:12px}}
.score{{color:#fff;border-radius:10px;padding:0 8px;font-weight:bold}}
</style></head><body><div class="bar"><b>Original videos: model descriptions and judge scores (0-100)</b> &nbsp;
Study <select id="study"><option value="">all</option><option>gesture</option><option>animation</option></select>
Type <select id="type"><option value="">all</option>{options}</select></div>{body}
<script>
const f=()=>document.querySelectorAll('section').forEach(s=>s.style.display=
 (!study.value||s.dataset.study==study.value)&&(!type.value||s.dataset.type==type.value||s.dataset.type=='all')?'':'none');
study.onchange=type.onchange=f;
</script></body></html>""", encoding="utf-8")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
