"""Perception check on the edited versions: judge the models' descriptions of each version against what that
version actually shows, with the simple 0-100 match judge (judge_descriptions.py, gpt-4.1-mini, temperature 0).

Animation (describe_materials.py, prompt v5, pure video): the story's slide list (as in the description judge v5),
  with each animation slide replaced by what the version shows: original = the animation's stage direction,
  paraphrase = a text slide with its paraphrase, blank = a blank slide. Original reuses the v5 judgments.
Gesture (test_gesture_omni.py --task describe): the story script (TSC_EXP_1_Stories.rtf) with each gesture replaced
  by what happens at that point: original = what the gesture looks like, form only (GESTURE_GOLD in make_gesture_versions.py), speech_text = the speaker holds
  still while its words appear on screen, blank = the speaker holds still.
Writes results/{animation,gesture}/perception/judgments/versions/description_judgments.jsonl and
results/sanity_checks/{animation,gesture}_versions_perception.{png,pdf} (mean judge score per model and version).
Run with --plot-only to redraw from saved judgments, --write-references to save every gold to processed/perception_judge_references.json.
"""
import argparse
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from judge_descriptions import JUDGE_PROMPT, judge_with_openai, parse_score, perceptual_gold
from make_animation_versions import PARAPHRASE
from make_gesture_versions import GESTURE, GESTURE_GOLD, GESTURE_WORDS, STORIES
from extract_gold_descriptions import rtf_to_text
from plot_model_barcharts import model_sort_key
from plot_sanity_checks import OUT, ROOT, label

JUDGE_MODEL = "gpt-4.1-mini"
ANIMATION = ROOT / "results" / "animation" / "perception"
GESTURE_DIR = ROOT / "results" / "gesture" / "perception"
GESTURE_JUDGE_PROMPT_VERSION = "gesture-3"
GESTURE_JUDGE_PROMPT = """Here is the correct description of a video in which a person tells a story. The spoken words are written out; text in square brackets describes what the person does at that point:

{gold}

Here is a model's description of the same video:

{model_response}

How well does the model's description match the correct description?
Answer with a single integer from 0 to 100.
0 = does not match at all.
100 = matches perfectly.
Output only the number."""
VERSIONS = {"animation": ["original", "paraphrase", "blank"], "gesture": ["original", "speech_text", "blank"]}
COLOURS = {"original": "#4c78a8", "paraphrase": "#f58518", "speech_text": "#f58518", "blank": "#bab0ac"}


def stem(path):
    return re.split(r"[\\/]", path)[-1].rsplit(".", 1)[0]


def animation_gold(entry, version):
    if version == "original":
        return perceptual_gold(entry)
    story = entry["task_name"].split("_")[0]
    return "\n".join(
        f"Slide {n}: " + (e["text"] if e["type"] == "text" else
                          f"Text: {PARAPHRASE[story, e['description']]}" if version == "paraphrase" else "Blank slide")
        for n, e in enumerate(entry["timeline"], start=1))


def gesture_scripts():
    scripts = {}
    for block in re.split(r"\n(?=[A-Z][a-zA-Z]+\d_\w+)", rtf_to_text(STORIES)):
        head, _, body = block.partition("\n")
        if not re.match(r"[A-Z][a-zA-Z]+\d_\w+", head.strip()):  # the RTF header before the first story
            continue
        scripts[head.strip()] =" ".join(body.split("Target inference")[0].split("Matching inference")[0].split())
    return scripts


def gesture_gold(script, version):
    def slot(match):
        words = GESTURE_WORDS[match.group(0)]
        said = "this " if match.group(0).startswith("this_") else ""  # co-speech gesture made while saying "this"
        return said + {"original": f"[{GESTURE_GOLD[match.group(0)]}]",
                "speech_text": f"[the speaker holds still while the words '{words}' appear on screen]",
                "blank": "[the speaker holds still]"}[version]
    return GESTURE.sub(slot, script)


def write_references():
    """processed/perception_judge_references.json: {study: {version: {video: gold}}}, the golds the judge compares against."""
    gold = json.load((ROOT / "processed" / "animation_gold_descriptions.json").open(encoding="utf-8"))
    scripts = gesture_scripts()
    golds = {"animation": {v: {e["task_name"]: animation_gold(e, v) for e in gold} for v in VERSIONS["animation"]},
             "gesture": {v: {name: gesture_gold(s, v) for name, s in sorted(scripts.items())} for v in VERSIONS["gesture"]}}
    out = ROOT / "processed" / "perception_judge_references.json"
    out.write_text(json.dumps(golds, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


def rows(path):
    for row in map(json.loads, path.open(encoding="utf-8")):
        if "-fp8" in path.name:  # Qwen3-Omni-30B run in 8-bit on a 48 GB GPU: keep apart from the bf16 run
            row["model"] += "-FP8"
        yield row


def jobs():
    gold = {e["task_name"]: e for e in json.load((ROOT / "processed" / "animation_gold_descriptions.json").open(encoding="utf-8"))}
    scripts = gesture_scripts()
    for version in VERSIONS["animation"][1:]:
        for path in sorted((ANIMATION / "descriptions" / "versions" / version).glob("*.jsonl")):
            for row in rows(path):
                if "response" in row:
                    yield "animation", version, row, JUDGE_PROMPT.format(
                        gold=animation_gold(gold[stem(row["source_video"])], version), model_response=row["response"])
    for version in VERSIONS["gesture"]:
        for path in sorted((GESTURE_DIR / "descriptions_versions" / version).glob("*.jsonl")):
            for row in rows(path):
                if "response" in row:
                    yield "gesture", version, row, GESTURE_JUDGE_PROMPT.format(
                        gold=gesture_gold(scripts[stem(row["source_video"])], version), model_response=row["response"])


def output(study):
    return (ANIMATION if study == "animation" else GESTURE_DIR) / "judgments" / "versions" / "description_judgments.jsonl"


def judge():
    done = {}
    for study in VERSIONS:
        if output(study).exists():
            for r in map(json.loads, output(study).open(encoding="utf-8")):
                done[study, r["version"], r["model"], r["video"]] = r
    for study, version, row, prompt in jobs():
        key = (study, version, row["model"], stem(row["source_video"]))
        if done.get(key, {}).get("score") is not None and done[key]["prompt"] == prompt:
            continue
        raw = judge_with_openai(JUDGE_MODEL, prompt)
        done[key] = dict(study=study, version=version, model=row["model"], video=key[3], score=parse_score(raw),
                         judge_raw=raw, judge_model=JUDGE_MODEL, prompt=prompt)
        print(*key, done[key]["score"])
    for study in VERSIONS:
        output(study).parent.mkdir(parents=True, exist_ok=True)
        with output(study).open("w", encoding="utf-8") as f:
            for r in done.values():
                if r["study"] == study:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load(study):
    rows = pd.read_json(output(study), lines=True)
    if study == "animation":  # original: the existing v5 judgments of the pure-video descriptions
        v5 = pd.read_json(ANIMATION / "judgments" / "v5" / "description_judgments_v5.jsonl", lines=True)
        v5 = v5[v5.input_mode == "pure-video"].drop_duplicates(["model", "source_video"], keep="last")
        rows = pd.concat([rows, v5.assign(version="original", video=v5.source_video.map(stem),
                                          score=v5.judgment_json.map(lambda j: j.get("overall_score") if isinstance(j, dict) else None))])
    return rows.dropna(subset=["score"])[["version", "model", "video", "score"]]


def plot(study):
    data = load(study)
    versions = sorted(set(data.version), key=lambda v: (v != "blank", v != "original"))  # blank, original, paraphrase
    stats = data.groupby(["version", "model"]).score.agg(["mean", "sem"])
    models = sorted(data.model.unique(), key=model_sort_key)[::-1]
    fig, ax = plt.subplots(figsize=(8, 1 + .5 * len(models)), dpi=180)
    y, width = np.arange(len(models)), .8 / len(versions)
    for k, version in enumerate(versions):
        s = stats.loc[version].reindex(models)
        offset = ((len(versions) - 1) / 2 - k) * width
        ax.barh(y + offset, s["mean"], width * .95, xerr=s["sem"], capsize=1.5, color=COLOURS[version], label=version.replace("speech_text", "paraphrase"),
                error_kw=dict(linewidth=.7))
        for yi, m, e in zip(y + offset, s["mean"], s["sem"].fillna(0)):
            if not np.isnan(m):
                ax.text(m + e + 1.5, yi, f"{m:.0f}", va="center", fontsize=6)
    ax.set_yticks(y, [label(m) for m in models], fontsize=8)
    ax.set_xlim(0, 108)
    ax.set_xlabel("judge score: how well the description matches what the version shows (0-100)", fontsize=8)
    ax.grid(axis="x", alpha=.25)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title(f"{study.title()} perception check by video version (gpt-4.1-mini judge, mean over videos ± SEM)",
                 fontsize=10, loc="left")
    fig.tight_layout()
    out = OUT.with_name(f"{study}_versions_perception")
    for fmt in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{fmt}"), bbox_inches="tight")
    print(f"Wrote {out}.png/.pdf")
    print(stats["mean"].unstack(0).reindex(models[::-1]).rename(index=label).round(0).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print one prompt per study and version, judge nothing.")
    parser.add_argument("--write-references", action="store_true", help="Only write processed/perception_judge_references.json.")
    args = parser.parse_args()
    if args.write_references:
        write_references()
    elif args.dry_run:
        seen = set()
        for study, version, row, prompt in jobs():
            if (study, version) not in seen:
                seen.add((study, version))
                print(f"=== {study} {version}\n{prompt}\n")
    else:
        if not args.plot_only:
            judge()
        for study in VERSIONS:
            if output(study).exists():
                plot(study)
