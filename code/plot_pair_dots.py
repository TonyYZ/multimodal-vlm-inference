"""Which gestures (and animations) each model fails on: one coloured dot per model and item.

(a) single gesture clip: partway or all the way?          (results/gesture/perception/magnitude_native_fps, single)
(b) two gesture clips side by side: which goes further?    (results/gesture/perception/magnitude_native_fps, pair)
(c) two gesture clips side by side: what is the difference? (judge_differences.py, gesture pairs)
(d) two animation clips side by side: what is the difference? (judge_differences.py, animation pairs)
Gesture panels (a)-(c) use each video's own frame rate (24/25/30 fps); extent and animation pairs 3 fps.
Each dot is % correct over the item's 4 trials (2 polarities x 2 clips or left/right orders).
Output: results/sanity_checks/pair_dots.{png,pdf}
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_model_barcharts import model_sort_key
from plot_sanity_checks import GESTURE_FPS, OUT, ROOT, label, load

GESTURES = {"1": "SI1\nturn wheel", "2": "SI2\nlift bar", "3": "SI3\npull bar", "4": "SI4\npull bar"}
ANIMATIONS = {"1": "SI1\npunching\nbag\n1 vs many", "2": "SI2\ntarget\nshooting\n1 vs 16",
              "3": "SI3\npainting\n\n1 vs 19"}
COLORS = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00"]  # Okabe-Ito (colour-blind safe), fixed model order
MARKERS = ["o", "s", "^", "D", "v"]


def panels():
    magnitude = load()[-1]
    magnitude["item"] = magnitude.source_video.str.extract(r"ScalarImplicature(\d)")[0]
    data = {"(a) Gesture, single clip: partway or all the way?": (magnitude[magnitude.statement_type == "single"], GESTURES),
            "(b) Gesture pair: which clip goes further?": (magnitude[magnitude.statement_type == "pair"], GESTURES)}
    judged = {}
    for task in {"difference", "extent", f"difference{GESTURE_FPS}", f"extent{GESTURE_FPS}"}:  # graded by judge_differences.py
        path = ROOT / "results" / "gesture" / "perception" / task / "judgments.jsonl"
        if path.exists():
            frame = pd.DataFrame(map(json.loads, path.open(encoding="utf-8")))
            frame["correct"] = (frame.label == "correct").astype(float)
            frame["item"] = frame.video.str.extract(r"ScalarImplicature(\d)")[0]
            judged[task] = frame
    if "difference" in judged:
        difference = judged["difference"]  # 3 fps; the 6 video-only models only have these animation runs
        gesture = judged.get(f"difference{GESTURE_FPS}", difference)
        data["(c) Gesture pair: what is the difference?"] = (gesture[gesture.trial == "gesture"], GESTURES)
    if f"extent{GESTURE_FPS}" in judged:
        data["(d) Gesture pair: how do they differ in how far they go?"] = (judged[f"extent{GESTURE_FPS}"], GESTURES)
    if "difference" in judged:
        data["(e) Animation pair: what is the difference?"] = (difference[difference.trial == "animation"], ANIMATIONS)
    return data


def main():
    data = panels()
    # The gesture panels (a) set the models: the 5 omni models, one colour each (the heatmap has all 11 for (d)).
    models = sorted(set(next(iter(data.values()))[0].model), key=model_sort_key)
    fig, axes = plt.subplots(1, len(data), figsize=(4.2 * len(data), 4.6), dpi=180, sharey=True,
                             gridspec_kw={"width_ratios": [len(items) for _, items in data.values()]})
    for ax, (title, (frame, items)) in zip(np.atleast_1d(axes), data.items()):
        scores = frame.groupby(["model", "item"]).correct.mean().mul(100)
        for k, model in enumerate(models):
            offset = (k - (len(models) - 1) / 2) * .13
            for x, item in enumerate(items):
                if (model, item) in scores:
                    ax.scatter(x + offset, scores[model, item], s=42, color=COLORS[k], marker=MARKERS[k],
                               edgecolor="white", linewidth=.8, zorder=3, label=label(model) if x == 0 else None)
        if "differ" not in title:
            ax.axhline(50, color="#444444", linestyle="--", linewidth=1)
            ax.text(len(items) - .5, 51, "chance", fontsize=7, color="#444444", ha="right", va="bottom")
        ax.set_xticks(range(len(items)), items.values(), fontsize=8)
        ax.set_xlim(-.5, len(items) - .5)
        for x in range(len(items) - 1):
            ax.axvline(x + .5, color="#dddddd", linewidth=.8)
        ax.set_ylim(-5, 105)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.grid(axis="y", alpha=.25)
    np.atleast_1d(axes)[0].set_ylabel("% correct (4 trials per item)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), frameon=False, fontsize=8.5,
               bbox_to_anchor=(.5, -.04))
    fig.tight_layout(rect=(0, .04, 1, 1))
    out = OUT.with_name("pair_dots")
    for fmt in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{fmt}"), bbox_inches="tight")
    print(f"Wrote {out}.png/.pdf")


if __name__ == "__main__":
    main()
