"""Per-gesture judge for the gesture perception check (original videos): instead of one overall match score, the judge
scores the model's free description separately for the spoken words and for each gesture slot of the story
(what the person does there: the gold gives the form only, not what it means).

The models' descriptions are the same as for the overall judge (test_gesture_omni.py --task describe, open prompt; no
answer options). The judge gets the same gold (judge_version_descriptions.py, original version) plus the list of its
gesture slots (the gold split at the brackets), and gives 0-100 for the words and for each gesture.
Writes results/gesture/perception/judgments/gesture_slots/original_judgments.jsonl and
results/sanity_checks/gesture_slots_perception.{png,pdf}: mean words score and mean gesture score per model.
Run with --video / --model to judge a subset (printing the judge's answer), --plot-only to redraw.
"""
import argparse
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from judge_descriptions import judge_with_openai
from judge_version_descriptions import GESTURE_DIR, JUDGE_MODEL, gesture_gold, gesture_scripts, rows, stem
from plot_model_barcharts import model_sort_key
from plot_sanity_checks import OUT, label

OUTPUT = GESTURE_DIR / "judgments" / "gesture_slots" / "original_judgments.jsonl"
PROMPT_VERSION = "slots-3"  # slots-3: form-only gold, the question asks what the person does
PROMPT = """Here is the correct description of a video in which a person tells a story. The spoken words are written out; text in square brackets describes what the person does at that point:

{gold}

The person makes these gestures:
{slots}

Here is a model's description of the same video:

{model_response}

How well does the model's description match the spoken words? And for each gesture, how well does the model's description describe what the person does at that point?
Answer with integers from 0 to 100 (0 = not at all, 100 = perfectly), in this format:
words: <score>
{format}
Output nothing else."""
SLOT = re.compile(r"\[([^\]]+)\]")  # one bracket of the gold: what the person does there (GESTURE_GOLD)


def prompt_for(gold, response):
    slots, formats = [], []
    for i, match in enumerate(SLOT.finditer(gold), 1):
        before = " ".join(SLOT.sub("___", gold[:match.start()]).split()[-6:])  # the words just before the gesture
        slots.append(f"{i}. After \"...{before}\": {match[1]}")
        formats.append(f"gesture {i}: <score>")
    return PROMPT.format(gold=gold, slots="\n".join(slots), model_response=response, format="\n".join(formats)), len(slots)


def parse(raw, n):
    scores = dict(re.findall(r"(words|gesture \d+):\s*(\d+)", raw))
    gestures = [int(scores[f"gesture {i}"]) if f"gesture {i}" in scores else None for i in range(1, n + 1)]
    return (int(scores["words"]) if "words" in scores else None), gestures


def judge(video=None, model=None):
    done = {}
    if OUTPUT.exists():
        done = {(r["model"], r["video"]): r for r in map(json.loads, OUTPUT.open(encoding="utf-8"))}
    scripts = gesture_scripts()
    for path in sorted((GESTURE_DIR / "descriptions_versions" / "original").glob("*.jsonl")):
        for row in rows(path):
            key = (row["model"], stem(row["source_video"]))
            if "response" not in row or (video and video != key[1]) or (model and model not in key[0]):
                continue
            prompt, n = prompt_for(gesture_gold(scripts[key[1]], "original"), row["response"])
            if done.get(key, {}).get("prompt") == prompt and None not in done[key]["gestures"]:
                continue
            raw = judge_with_openai(JUDGE_MODEL, prompt)
            words, gestures = parse(raw, n)
            done[key] = dict(model=key[0], video=key[1], words=words, gestures=gestures, judge_raw=raw,
                             judge_model=JUDGE_MODEL, prompt_version=PROMPT_VERSION, prompt=prompt)
            print(*key, words, gestures)
            if video or model:
                print(prompt, "\n---\n" + raw)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as f:
        for r in done.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def plot():
    data = pd.read_json(OUTPUT, lines=True)
    data["gesture"] = data.gestures.map(lambda g: np.mean([s for s in g if s is not None]))
    stats = data.groupby("model")[["words", "gesture"]].agg(["mean", "sem"])
    models = sorted(stats.index, key=model_sort_key)
    fig, ax = plt.subplots(figsize=(9, 0.9 * len(models) + 1.2))
    y = np.arange(len(models))
    for k, (column, name, colour) in enumerate((("words", "spoken words", "#bab0ac"),
                                                 ("gesture", "gestures (mean over slots)", "#4c78a8"))):
        means, sems = stats.loc[models, (column, "mean")], stats.loc[models, (column, "sem")]
        bars = ax.barh(y + (k - .5) * .38, means, .36, xerr=sems, color=colour, label=name, capsize=2,
                       error_kw=dict(lw=.8))
        ax.bar_label(bars, [f"{m:.0f}" for m in means], padding=14, fontsize=8)
    ax.set_yticks(y, [label(m) for m in models])
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("judge score (0-100)")
    ax.grid(axis="x", alpha=.3)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Gesture perception, original videos: per-gesture judge (gpt-4.1-mini, mean over videos ± SEM)",
                 fontsize=10, loc="left")
    fig.tight_layout()
    out = OUT.with_name("gesture_slots_perception")
    for fmt in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{fmt}"), bbox_inches="tight")
    print("Wrote", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video")
    parser.add_argument("--model")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        judge(args.video, args.model)
    if not (args.video or args.model):
        plot()
