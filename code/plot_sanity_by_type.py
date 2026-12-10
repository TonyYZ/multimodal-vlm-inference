"""Sanity checks (a)-(d) split by inference type (models x types heatmaps).

(a) Gesture / (b) animation clear controls: cell = clear-true minus clear-false mean rating (ideal 100).
(c) Slide-by-slide description / (d) sentence transcription: cell = mean judge score (0-100).
The type is the story name without its number (e.g. ScalarImplicature3 -> Scalar implicature).
The "All" column is the item-pooled mean shown in sanity_checks.png; rows keep that figure's ranking.
The bottom "Type mean" row averages the model rows (all models equally weighted).
Gesture magnitude (e, f) is scalar implicature only, so it is not split.
Output: results/sanity_checks/sanity_checks_by_type.{png,pdf}
"""
import re

import matplotlib.pyplot as plt

from plot_sanity_checks import OUT, label, load, name, summary

TYPES = {"ScalarImplicature": "Scalar implicature", "Presupposition": "Presupposition", "Supplement": "Supplement",
         "Homogeneity": "Homogeneity", "Iconicity": "Iconicity"}  # order of the original papers (Tieu et al.)


def add_type(frame):
    frame = frame.copy()
    frame["type"] = frame.source_video.map(lambda v: TYPES[re.match(r"[A-Za-z]+", name(v))[0]])
    return frame


def type_columns(frame):
    types = [t for t in TYPES.values() if t in set(frame.type)]
    counts = frame.groupby("type").source_video.nunique()
    return types, [f"{t}\n(n={counts[t]})" for t in types] + ["All"]


def heatmap(ax, table, columns, title, colorbar_label, vmin):
    """table: models x (types + All); a 'Type mean' row (mean over models) is added at the bottom."""
    table = table.copy()
    table.loc["Type mean"] = table.mean()
    rows = [label(m) for m in table.index[:-1]] + ["Type mean"]
    values = table.to_numpy()
    image = ax.imshow(values, cmap="Blues", vmin=vmin, vmax=100, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(columns)):
            ax.text(j, i, f"{values[i, j]:.0f}", ha="center", va="center", fontsize=8.5,
                    fontweight="bold" if i == len(rows) - 1 else "normal",
                    color="white" if values[i, j] > vmin + .6 * (100 - vmin) else "black")
    ax.axvline(len(columns) - 1.5, color="black", linewidth=1.5)  # separates the "All" column
    ax.axhline(len(rows) - 1.5, color="black", linewidth=1.5)  # separates the "Type mean" row
    ax.set_xticks(range(len(columns)), columns, fontsize=9)
    ax.set_yticks(range(len(rows)), rows, fontsize=8.5)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=10, loc="left")
    plt.colorbar(image, ax=ax, fraction=.04, pad=.02).set_label(colorbar_label, fontsize=8)


def control_heatmap(ax, frame, title):
    frame = add_type(frame)
    types, columns = type_columns(frame)
    true, false = (frame[frame.statement_type == kind] for kind in ("clear_true", "clear_false"))
    mean = lambda f: f.pivot_table(index="model", columns="type", values="score").reindex(columns=types)
    gap = mean(true) - mean(false)
    gap["All"] = summary(true, "score")["mean"] - summary(false, "score")["mean"]
    gap = gap.sort_values("All", ascending=False, kind="stable")
    heatmap(ax, gap, columns, title, "clear true − clear false (rating points)", vmin=-20)


def score_heatmap(ax, frame, title):
    frame = add_type(frame)
    types, columns = type_columns(frame)
    overall = summary(frame, "score")
    mean = frame.pivot_table(index="model", columns="type", values="score").reindex(index=overall.index, columns=types)
    mean["All"] = overall["mean"]
    heatmap(ax, mean, columns, title, "mean judge score (0-100)", vmin=0)


def main():
    controls, animation, descriptions, sentences, _ = load()
    fig, axes = plt.subplot_mosaic([["a", "b"], ["c", "d"]], figsize=(19, 12.5), dpi=180,
                                   gridspec_kw=dict(height_ratios=[1, 1.4]))
    control_heatmap(axes["a"], controls, "(a) Gesture: clear controls, true − false gap (ideal 100)")
    control_heatmap(axes["b"], animation, "(b) Animation: clear controls, true − false gap (ideal 100, pure video)")
    score_heatmap(axes["c"], descriptions, "(c) Animation: slide-by-slide description (v5, pure video)")
    score_heatmap(axes["d"], sentences, "(d) Animation: sentence transcription (pure video)")
    fig.suptitle("Sanity checks by inference type (gesture magnitude is scalar implicature only, so not split)",
                 fontsize=12, x=.02, ha="left")
    fig.tight_layout()
    out = OUT.with_name("sanity_checks_by_type")
    for fmt in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{fmt}"), bbox_inches="tight")
    print(f"Wrote {out}.png/.pdf")


if __name__ == "__main__":
    main()
