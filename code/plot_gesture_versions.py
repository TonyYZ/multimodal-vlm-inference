"""Gesture clear controls on three versions of each video (Yair's ceiling / floor check).

  original     - speech plus gesture (results/gesture/inference/clear_controls)
  original, no mask note - the same videos without the prompt's note on the face blur (clear_controls_no_mask_note)
  paraphrase   - each gesture replaced by its words on screen, over a frozen frame (clear_controls_speech_text)
  blank        - each gesture replaced by the frozen frame before it (clear_controls_blank)
Score = clear-true minus clear-false rating per story (ideal 100); bars are means over stories +/- SEM.
If a model integrates the gestures, original ~ speech and both clearly above blank.
(a) per model, (b) per inference type (mean over models). Iconicity uses matching / mismatching statements.
Frame rate: GESTURE_FPS in plot_sanity_checks.py.
Output: results/sanity_checks/gesture_versions.{png,pdf}
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_model_barcharts import model_sort_key
from plot_sanity_by_type import TYPES, add_type
from plot_sanity_checks import GESTURE_FPS, OUT, ROOT, label, read

VERSIONS = {"original": ("clear_controls", "#4c78a8"),
            "original, no mask note": ("clear_controls_no_mask_note", "#9ecae9"), "paraphrase": ("clear_controls_speech_text", "#72b7b2"),
            "blank": ("clear_controls_blank", "#bab0ac")}


def gaps():
    frames = []
    for version, (folder, _) in VERSIONS.items():
        paths = sorted((ROOT / "results" / "gesture" / "inference" / f"{folder}{GESTURE_FPS}").glob("*_ratings.jsonl"))
        if not paths:
            continue
        rows = read(paths)
        rows = rows[rows.score.notna()].drop_duplicates(["model", "source_video", "statement_type"], keep="last")
        rows["video"] = rows.source_video.str.replace("\\", "/").str.split("/").str[-1]
        wide = rows.pivot_table(index=["model", "video"], columns="statement_type", values="score").dropna()
        frames.append((wide.clear_true - wide.clear_false).rename("gap").reset_index().assign(version=version))
    data = pd.concat(frames)
    return add_type(data.assign(source_video=data.video))


def grouped(ax, stats, groups, title, xlabels):
    versions = [v for v in VERSIONS if v in stats.index.get_level_values("version")]
    width = .8 / len(versions)
    for k, version in enumerate(versions):
        s = stats.xs(version, level="version").reindex(groups)
        x = np.arange(len(groups)) + (k - (len(versions) - 1) / 2) * width
        ax.bar(x, s["mean"], width * .92, yerr=s["sem"], capsize=2, color=VERSIONS[version][1], label=version)
        for xi, m, e in zip(x, s["mean"], s["sem"].fillna(0)):
            ax.text(xi, m + e + 2 if m >= 0 else m - e - 2, f"{m:.0f}", ha="center",
                    va="bottom" if m >= 0 else "top", fontsize=7)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xticks(range(len(groups)), xlabels, fontsize=8.5)
    ax.set_ylim(-40, 110)
    ax.set_ylabel("clear true − clear false (rating points)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False, fontsize=8, ncol=len(versions), loc="upper left")


def main():
    data = gaps()
    models = sorted(set(data.model), key=model_sort_key)
    per_model = data.groupby(["version", "model"]).gap.agg(["mean", "sem"])
    types = [t for t in TYPES.values() if t in set(data.type)]
    by_type = data.groupby(["version", "type", "model"]).gap.mean().groupby(["version", "type"]).agg(["mean", "sem"])
    fig, axes = plt.subplots(2, 1, figsize=(13, 10), dpi=180)
    grouped(axes[0], per_model, models, "(a) Per model (mean over 36 stories ± SEM)", [label(m) for m in models])
    grouped(axes[1], by_type, types, "(b) Per inference type (mean over models ± SEM across models)",
            [f"{t}\n(n={data[data.type == t].video.nunique()})" for t in types])
    fig.suptitle("Gesture clear controls on three video versions (plus the original without the mask note):\n"
                 "original (speech + gesture), paraphrase (gesture → words on screen), blank (gesture → frozen frame)", fontsize=11, x=.02, ha="left")
    fig.tight_layout()
    out = OUT.with_name("gesture_versions")
    for fmt in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{fmt}"), bbox_inches="tight")
    print(per_model.unstack("version")["mean"].round(0).to_string())
    print(f"Wrote {out}.png/.pdf")


if __name__ == "__main__":
    main()
