"""Gesture frame-rate sweep: does sampling the gesture videos at more than 3 fps help the omni models?

Same items and prompts as the main runs, at 3 fps (main runs), 6, 10, 12 fps and the native frame rate
(test_gesture_omni.py --fps; 10 fps has only the magnitude tasks). One panel per measure, one line per model,
black = mean over models.
  magnitude single / pair: % correct on "partway or all the way?" / "which goes further?" (chance 50).
  extent correct / reversed: of the 16 items, how many the GPT-4.1 judge (judge_differences.py) labels
    correct, or reversed (the right answer with left and right swapped).
  paraphrase clear true / false: mean rating on the clear controls with each gesture replaced by its words on
    screen (ideal 100 / 0), a check that long video inputs don't by themselves break the models.
Output: results/sanity_checks/gesture_fps_sweep.{png,pdf}
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_model_barcharts import model_sort_key
from plot_sanity_checks import MANIFEST, OUT, ROOT, label, leading_score, name, read

GESTURE = ROOT / "results" / "gesture"
RATES = {"3": "", "6": "_fps6", "10": "_fps10", "12": "_fps12", "native": "_native_fps"}
PANELS = {  # measure: (title, y label, reference line)
    "magnitude single": ("Magnitude, single clip", "% correct", 50),
    "magnitude pair": ("Magnitude, side by side", "% correct", 50),
    "extent correct": ("Extent, correct", "items (of 16)", None),
    "extent reversed": ("Extent, reversed", "items (of 16)", None),
    "speech text clear_true": ("Paraphrase control, clear true (ideal 100)", "mean rating", None),
    "speech text clear_false": ("Paraphrase control, clear false (ideal 0)", "mean rating", None),
}
COLOURS = ["#0072b2", "#e69f00", "#009e73", "#cc79a7", "#d55e00"]  # Okabe-Ito, colourblind-safe


def load():
    answers = {name(r.video): r.answer for r in pd.read_csv(MANIFEST).itertuples()}
    rows = []
    for rate, suffix in RATES.items():
        folder = GESTURE / "perception" / f"magnitude{suffix}"
        if folder.exists():
            m = read(sorted(folder.glob("*_magnitude.jsonl"))).drop_duplicates(["model", "source_video"], keep="last")
            response = m.response.fillna("").str.lower()
            choice = np.select([response.str.contains(c) for c in ("partway", "all the way", "left", "right")],
                               ["partway", "all the way", "left", "right"], "")
            m["value"] = (choice == m.source_video.map(name).map(answers)) * 100
            rows.append(m.groupby(["statement_type", "model"]).value.mean().reset_index()
                        .assign(measure=lambda d: "magnitude " + d.statement_type, rate=rate))
        path = GESTURE / "perception" / f"extent{suffix}" / "judgments.jsonl"
        if path.exists():
            e = pd.DataFrame(map(json.loads, path.open(encoding="utf-8")))
            for kind in ("correct", "reversed"):
                rows.append((e.label == kind).groupby(e.model).sum().rename("value").reset_index()
                            .assign(measure=f"extent {kind}", rate=rate))
        folder = GESTURE / "inference" / f"clear_controls_speech_text{suffix}"
        if folder.exists():
            r = read(sorted(folder.glob("*_ratings.jsonl")))
            r["value"] = r.response.map(leading_score)
            r = r.drop_duplicates(["model", "source_video", "statement_type"], keep="last").dropna(subset=["value"])
            rows.append(r.groupby(["statement_type", "model"]).value.mean().reset_index()
                        .assign(measure=lambda d: "speech text " + d.statement_type, rate=rate))
    return pd.concat(rows)[["measure", "rate", "model", "value"]]


def main():
    data = load()
    models = sorted(data.model.unique(), key=model_sort_key)
    x = np.arange(len(RATES))
    fig, axes = plt.subplots(3, 2, figsize=(11, 10.5), dpi=180)
    for ax, (measure, (title, ylabel, chance)) in zip(axes.flat, PANELS.items()):
        table = data[data.measure == measure].pivot_table(index="model", columns="rate", values="value")
        table = table.reindex(index=models, columns=list(RATES))
        for model, colour in zip(models, COLOURS):
            values = table.loc[model]
            ok = values.notna().values
            ax.plot(x[ok], values[ok], marker="o", markersize=4, linewidth=1.2, color=colour, alpha=.85,
                    label=label(model))
        mean = table.mean()
        ok = mean.notna().values
        ax.plot(x[ok], mean[ok], marker="s", markersize=5, linewidth=2.4, color="black", label="Mean over models")
        for xi, m in zip(x[ok], mean[ok]):
            ax.annotate(f"{m:.0f}" if "extent" not in measure else f"{m:.1f}", (xi, m), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=7, fontweight="bold")
        if chance is not None:
            ax.axhline(chance, color="#444444", linestyle="--", linewidth=.9)
            ax.text(x[-1] + .35, chance + 1, "chance", va="bottom", ha="right", fontsize=7, color="#444444")
        ax.set_xticks(x, [f"{r} fps" if r != "native" else "native" for r in RATES])
        ax.set_xlim(-.4, len(RATES) - .4)
        ax.set_ylim(*((-1, 16.5) if "extent" in measure else (-3, 103)))
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8)
    fig.suptitle("Gesture frame-rate sweep: perception and the paraphrase control at 3, 6, 10, 12 fps and native "
                 "(10 fps: magnitude only)", fontsize=11, x=.02, ha="left")
    fig.tight_layout(rect=(0, .04, 1, .97))
    out = OUT.with_name("gesture_fps_sweep")
    for fmt in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{fmt}"), bbox_inches="tight")
    print(f"Wrote {out}.png/.pdf")


if __name__ == "__main__":
    main()
