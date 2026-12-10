"""Pair sanity checks (plot_pair_dots.py panels) in the heatmap style of plot_sanity_by_type.py.

Cell = % correct per model and item (4 trials per item); "All" = % correct over all the panel's trials;
rows sorted by "All"; bottom "Type mean" row = mean over models.
Output: results/sanity_checks/pair_heatmap.{png,pdf}
"""
import matplotlib.pyplot as plt

from plot_pair_dots import panels
from plot_sanity_by_type import heatmap
from plot_sanity_checks import OUT


def pair_heatmap(ax, frame, items, title):
    table = frame.pivot_table(index="model", columns="item", values="correct").reindex(columns=list(items)) * 100
    table["All"] = frame.groupby("model").correct.mean() * 100
    table = table.sort_values("All", ascending=False, kind="stable")
    heatmap(ax, table, list(items.values()) + ["All"], title, "% correct", vmin=0)
    if "label" in frame:  # judged open answers: show how many named the difference with left and right swapped
        reversed_ = frame.groupby("model").label.agg(lambda s: f"{(s == 'reversed').sum()}/{len(s)}")
        ticks = [f"{tick.get_text()}\nreversed {reversed_[model]}" for tick, model in zip(ax.get_yticklabels(), table.index)]
        ax.set_yticklabels(ticks + ["Type mean"], fontsize=8.5)
        ax.get_yticklabels()[-1].set_fontweight("bold")


def main():
    data = panels()
    fig, axes = plt.subplot_mosaic([["a", "b"], ["c", "d"], ["e", "."]], figsize=(15, 14), dpi=180,
                                  height_ratios=[1, 1, 1.8])  # (e) has all 11 models
    for ax, (title, (frame, items)) in zip(axes.values(), data.items()):
        pair_heatmap(ax, frame, items, title)
    fig.suptitle("Side-by-side sanity checks per item (scalar implicature items only)", fontsize=12, x=.02, ha="left")
    fig.tight_layout()
    out = OUT.with_name("pair_heatmap")
    for fmt in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{fmt}"), bbox_inches="tight")
    print(f"Wrote {out}.png/.pdf")


if __name__ == "__main__":
    main()
