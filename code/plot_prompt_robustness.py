"""Prompt robustness (animation, pure video): model − human effect differences under each rating prompt.

One panel per prompt version, all at the same number of pseudo-participants. Cells show
d_model − d_human (human-comparison LRT) with significance stars; the top row gives the human effect d
for reference. Models failing the inclusion criteria under that prompt are marked "excluded".
Inputs: results/animation/sampling_pilot/prompt_robustness/<version>/{sampled_likelihood_ratio_tests,validity,
effect_distributions}.csv. Output: results/animation/sampling_pilot/prompt_robustness/prompt_robustness.{png,pdf}
and summary.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_model_barcharts import model_sort_key
from plot_sampled_heatmap import PILOT, TESTS, draw, key_rows

OUT = PILOT / "prompt_robustness"
VERSIONS = {
    "old": 'Old: "…to what degree does the video suggest…" (labels: suggested)',
    "v2": 'Current: "To what degree do you infer…" (labels: suggested)',
    "nolabels": 'A′: "To what degree do you infer…" (no labels, as humans)',
    "likely": 'B: "How likely is it that … is true?" (labels: certainly false/true)',
}


def load(version):
    folder = OUT / version
    lrt = key_rows(pd.read_csv(folder / "sampled_likelihood_ratio_tests.csv", keep_default_na=False))
    validity = pd.read_csv(folder / "validity.csv", keep_default_na=False)
    excluded = {m.rsplit(" | T=", 1)[0] for m in validity.loc[validity.included.astype(str) != "True", "model"]}
    effects = pd.read_csv(folder / "effect_distributions.csv", keep_default_na=False)
    effects["source"] = effects.model.str.rsplit(" | T=", n=1).str[0]
    equivalent = {(r.source, r.condition, r.environment) for r in effects.itertuples() if str(r.equivalent) == "True"}
    return lrt, excluded, equivalent, int(validity.n_samples.astype(int).max())


def main():
    versions = [v for v in VERSIONS if (OUT / v / "sampled_likelihood_ratio_tests.csv").exists()]
    data = {v: load(v) for v in versions}
    models = sorted({m for lrt, *_ in data.values() for m in lrt.model} - {"Human"}, key=model_sort_key)
    rows = ["Human d (reference)", *[m.split(" | ")[0].split("/")[-1].replace("-Instruct", "") for m in models]]
    fig, axes = plt.subplots(2, 2, figsize=(17, 2 * (1.2 + .32 * len(rows))), dpi=180,
                             gridspec_kw=dict(wspace=.04, hspace=.32))
    summary = []
    for ax, version in zip(axes.flat, versions):
        lrt, excluded, equivalent, n = data[version]
        comparison = lrt[lrt.analysis == "human comparison"].set_index(["model", "condition", "environment"])
        human = lrt[(lrt.analysis == "within") & (lrt.model == "Human")].set_index(["condition", "environment"])
        cell = lambda m, t, col: comparison.loc[(m, *t), col] if (m, *t) in comparison.index else np.nan
        values = np.array([[np.nan] * len(TESTS)] + [[cell(m, t, "d_scale_estimate") for t in TESTS] for m in models])
        pvalues = np.array([[1.0] * len(TESTS)] + [[cell(m, t, "p_value") for t in TESTS] for m in models])
        marks = [[""] * len(TESTS)] + [["≈" if (m, *t) in equivalent else "" for t in TESTS] for m in models]
        image = draw(ax, values, pvalues, marks, rows, f"{VERSIONS[version]}   (n = {n})", 120)
        for i, m in enumerate(models, start=1):  # grey out models failing the inclusion criteria under this prompt
            if m in excluded:
                ax.add_patch(plt.Rectangle((-.5, i - .5), len(TESTS), 1, color="white", alpha=.75, zorder=3))
                ax.text(len(TESTS) / 2 - .5, i, "excluded (failed inclusion criteria)", ha="center", va="center",
                        fontsize=8, color="#444444", zorder=4)
        for j, t in enumerate(TESTS):
            ax.text(j, 0, f"{human.loc[t, 'd_scale_estimate']:+.0f}", ha="center", va="center", fontsize=8,
                    color="#555555", fontweight="bold")
        if ax not in axes[:, 0]:
            ax.set_yticks([])
        for m in models:
            if m in excluded:
                continue
            p = [cell(m, t, "p_value") for t in TESTS]
            d = [cell(m, t, "d_scale_estimate") for t in TESTS]
            summary.append(dict(version=version, model=m, n_different=int(np.nansum(np.array(p) < .05)),
                                n_equivalent=sum((m, *t) in equivalent for t in TESTS),
                                mean_abs_difference=np.nanmean(np.abs(d)),
                                si_positive_difference=d[0]))
    for ax in axes.flat[len(versions):]:
        ax.axis("off")
    fig.colorbar(image, ax=axes, orientation="horizontal", fraction=.025, pad=.06,
                 label="d_model − d_human (blue: weaker than humans, red: stronger); * LRT p < .05, ≈ TOST ±20")
    fig.suptitle("Prompt robustness, animation (pure video, T = 1): model − human difference in each effect",
                 fontsize=13, x=.02, ha="left", y=.995)
    for fmt in ("png", "pdf"):
        fig.savefig(OUT / f"prompt_robustness.{fmt}", bbox_inches="tight")
    table = pd.DataFrame(summary)
    table.to_csv(OUT / "summary.csv", index=False)
    print(table.groupby("version", sort=False)[["n_different", "n_equivalent", "mean_abs_difference",
                                                "si_positive_difference"]].mean().round(1))
    print(f"Wrote {OUT / 'prompt_robustness.png'}")


if __name__ == "__main__":
    main()
