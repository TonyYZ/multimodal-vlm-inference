"""Panels of the sanity checks.

(a) Gesture clear controls: mean 0-100 rating for clear-true vs clear-false statements.
(b) Animation clear controls (pure video): the same, for the animation stories.
(c) Animation slide-by-slide description (v5 prompt, pure video): mean judge score (gpt-4.1-mini, 0-100).
(d) Animation sentence transcription (Yair's prompt): mean judge score (gpt-4.1-mini, 0-100).
(e) Gesture magnitude, single clip: accuracy of "partway" vs "all the way".
(f) Gesture magnitude, side by side: accuracy of "left" vs "right" (which clip goes further).
Models are ranked best first: by mean score, or for (a)/(b) by the clear-true minus clear-false gap.
Error bars are standard errors over items. Reruns are deduplicated by keeping the last row.
Output: results/sanity_checks/sanity_checks.{png,pdf}
"""
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_model_barcharts import model_sort_key

ROOT = Path(__file__).resolve().parents[1]
# Gesture runs: "" = 3 fps; "_native_fps" = each video's own frame rate (24/25/30 fps). Used by all sanity plots.
GESTURE_FPS = ""
CONTROLS = ROOT / "results" / "gesture" / "inference" / f"clear_controls{GESTURE_FPS}"
ANIMATION_CONTROLS = ROOT / "results" / "animation" / "inference" / "clear_controls"
DESCRIPTIONS = ROOT / "results" / "animation" / "perception" / "judgments" / "v5" / "description_judgments_v5.jsonl"
SENTENCES = ROOT / "results" / "animation" / "perception" / "judgments" / "sentences" / "sentence_judgments.jsonl"
MAGNITUDE = ROOT / "results" / "gesture" / "perception" / f"magnitude{GESTURE_FPS}"
MANIFEST = ROOT / "processed" / "gesture_magnitude" / "manifest.csv"
OUT = ROOT / "results" / "sanity_checks" / "sanity_checks"
BLUE, GRAY = "#4c78a8", "#8c8c8c"


def read(paths):
    rows = []
    for path in paths:
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            if "-fp8" in name(path):  # Qwen3-Omni-30B run in 8-bit on a 48 GB GPU: keep apart from the bf16 run
                row["model"] += "-FP8"
            rows.append(row)
    return pd.DataFrame(rows)


def name(path):
    return str(path).replace("\\", "/").split("/")[-1]


def label(model):
    return model.split("/")[-1].replace("-Instruct", "")


def summary(frame, column):
    """Best first: highest mean on top (ties keep the usual model order)."""
    stats = frame.groupby("model")[column].agg(["mean", "sem", "count"])
    stats = stats.loc[sorted(stats.index, key=model_sort_key)]
    return stats.sort_values("mean", ascending=False, kind="stable")


def bars(ax, stats, title, xlabel, chance=None, scale=1):
    y = np.arange(len(stats))
    ax.barh(y, stats["mean"] * scale, xerr=stats["sem"] * scale, capsize=3, color=BLUE)
    for i, (value, error) in enumerate(zip(stats["mean"] * scale, stats["sem"].fillna(0) * scale)):
        ax.text(value + error + 2, i, f"{value:.0f}", va="center", fontsize=8)
    if chance is not None:
        ax.axvline(chance, color="#444444", linestyle="--", linewidth=1)
        ax.text(chance + 1, len(stats) - .55, "chance", fontsize=8, color="#444444")
    ax.set_yticks(y, [f"{label(m)} (n={n})" for m, n in zip(stats.index, stats["count"])], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="x", alpha=.25)


def leading_score(response):
    """The rating: the number the response starts with, or (prompt variant "repeat") the number on its last line or at its end."""
    match = (re.match(r"\s*(\d{1,3})(?:\s|$)", str(response))
             or re.fullmatch(r"\D{0,15}?(\d{1,3})\W*", str(response).strip().splitlines()[-1].strip() if str(response).strip() else "")
             or re.search(r"[.!?\"]\s+(\d{1,3})\W*$", str(response).strip()))  # "... will not. 100"
    return float(match[1]) if match and int(match[1]) <= 100 else None


def control_panel(ax, controls, title):
    true, false = (summary(controls[controls.statement_type == kind], "score") for kind in ("clear_true", "clear_false"))
    order = (true["mean"] - false["mean"]).sort_values(ascending=False, kind="stable").index  # biggest true-false gap on top
    true, false = true.loc[order], false.loc[order]
    y = np.arange(len(true))
    for offset, stats, color, text in ((-.18, true, BLUE, "clear true (ideal 100)"),
                                       (.18, false, GRAY, "clear false (ideal 0)")):
        ax.barh(y + offset, stats["mean"], .36, xerr=stats["sem"], capsize=3, color=color, label=text)
        for i, (value, error) in enumerate(zip(stats["mean"], stats["sem"].fillna(0))):
            ax.text(value + error + 2, i + offset, f"{value:.0f}", va="center", fontsize=8)
    ax.set_yticks(y, [f"{label(m)} (n={n})" for m, n in zip(true.index, true["count"])], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("Mean rating (0-100)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="x", alpha=.25)
    ax.legend(frameon=False, fontsize=8, loc="lower right")


def load():
    """Gesture controls, animation controls, descriptions, sentences and magnitude, one row per model x item."""
    controls = read(sorted(CONTROLS.glob("*_ratings.jsonl")))
    controls = controls[controls.score.notna()].drop_duplicates(["model", "source_video", "statement_type"], keep="last")
    animation = read(sorted(ANIMATION_CONTROLS.glob("*_pure_video_ratings.jsonl")))
    animation["score"] = animation.response.map(leading_score)
    animation = animation.dropna(subset=["score"]).drop_duplicates(["model", "source_video", "statement_type"], keep="last")

    descriptions = read([DESCRIPTIONS])
    descriptions = descriptions[descriptions.input_mode == "pure-video"]
    descriptions["score"] = descriptions.judgment_json.map(lambda j: j.get("overall_score") if isinstance(j, dict) else None)
    descriptions = descriptions.drop_duplicates(["model", "source_video"], keep="last").dropna(subset=["score"])

    sentences = read([SENTENCES])
    sentences["score"] = sentences.judgment_json.map(lambda j: j.get("overall_score") if isinstance(j, dict) else None)
    sentences = sentences.drop_duplicates(["model", "source_video"], keep="last").dropna(subset=["score"])

    answers = {name(row.video): row.answer for row in pd.read_csv(MANIFEST).itertuples()}
    magnitude = read(sorted(MAGNITUDE.glob("*_magnitude.jsonl")))
    magnitude = magnitude.drop_duplicates(["model", "source_video"], keep="last")
    magnitude["answer"] = magnitude.source_video.map(name).map(answers)
    response = magnitude.response.fillna("").str.lower()
    magnitude["choice"] = np.select(
        [response.str.contains("partway"), response.str.contains("all the way"),
         response.str.contains("left"), response.str.contains("right")],
        ["partway", "all the way", "left", "right"], "")
    magnitude["correct"] = (magnitude.choice == magnitude.answer).astype(float)
    return controls, animation, descriptions, sentences, magnitude


def main():
    controls, animation, descriptions, sentences, magnitude = load()
    fig, axes = plt.subplot_mosaic([["a", "b"], ["c", "d"], ["e", "f"]],
                                   figsize=(19, 17), dpi=180, gridspec_kw=dict(height_ratios=[1.3, 1, 1]))
    control_panel(axes["a"], controls, "(a) Gesture: clear true / false controls")
    control_panel(axes["b"], animation, "(b) Animation: clear true / false controls (pure video)")
    bars(axes["c"], summary(descriptions, "score"), "(c) Animation: slide-by-slide description (v5 prompt, pure video)",
         "Mean judge score (0-100)")
    bars(axes["d"], summary(sentences, "score"), "(d) Animation: sentence transcription (pure video)",
         "Mean judge score (0-100)")
    bars(axes["e"], summary(magnitude[magnitude.statement_type == "single"], "correct"),
         "(e) Gesture magnitude: single clip (partway / all the way)", "Accuracy (%)", chance=50, scale=100)
    bars(axes["f"], summary(magnitude[magnitude.statement_type == "pair"], "correct"),
         "(f) Gesture magnitude: side by side (which goes further)", "Accuracy (%)", chance=50, scale=100)

    fig.suptitle("Sanity checks", fontsize=12, x=.02, ha="left")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "pdf"):
        fig.savefig(OUT.with_suffix(f".{fmt}"), bbox_inches="tight")
    print(f"Wrote {OUT}.png/.pdf")
    print("single-clip choices:\n", magnitude[magnitude.statement_type == "single"].groupby("model").choice.value_counts())


if __name__ == "__main__":
    main()
