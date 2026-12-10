"""Does changing the rating prompt change the model effects? (animation, pure video)

For each model and test, the per-pseudo-participant effect d (as in sampled_human_comparison.py) under a prompt
version is compared with d under the current prompt (v2), both at n = 22:
  difference  - Welch t-test of d_version vs d_current (p < .05: the prompt changed the effect)
  equivalence - TOST: is d_version - d_current reliably within +/- margin points (default 20)?
Each cell is then "stable" (equivalent), "changed" (different, not equivalent), "small change" (both)
or "inconclusive" (neither). Per model, the profile correlation is the correlation of its 7 mean effects
under the two prompts.
Inputs: results/animation/sampling_pilot/prompt_robustness/<version>/pseudo_participant_ratings.csv.
Output (same folder): prompt_stability.csv, prompt_stability_summary.csv, prompt_stability.{png,pdf}.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from plot_model_barcharts import model_sort_key
from plot_prompt_robustness import OUT, VERSIONS
from plot_sampled_heatmap import TESTS, draw
from sampled_human_comparison import contrasts, equivalence_test

BASE = "v2"


def effects(version):
    ratings = pd.read_csv(OUT / version / "pseudo_participant_ratings.csv", keep_default_na=False)
    ratings = ratings[ratings.source != "Human"]
    ratings["Story"] = ratings.Story.astype(str)
    ratings["value"] = pd.to_numeric(ratings.value)
    ratings["participant"] = ratings.source + "|" + ratings.participant
    d = contrasts(ratings)
    d["model"] = d.participant.str.split("|").str[0]
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin", type=float, default=20)
    args = parser.parse_args()
    base = effects(BASE)
    rows = []
    for version in [v for v in VERSIONS if v != BASE]:
        other = effects(version)
        for model in sorted(set(base.model) & set(other.model), key=model_sort_key):
            for condition, environment in TESTS:
                pick = lambda d: d[(d.model == model) & (d.condition == condition)
                                   & (d.environment == environment)].d.dropna().to_numpy()
                a, b = pick(other), pick(base)
                result = equivalence_test(a, b, args.margin)
                rows.append(dict(version=version, model=model, condition=condition, environment=environment,
                                 d_version=a.mean(), d_current=b.mean(), difference=a.mean() - b.mean(),
                                 p_difference=ttest_ind(a, b, equal_var=False).pvalue, **result))
    table = pd.DataFrame(rows)
    table["equivalent"] = table.tost_p < .05
    table["verdict"] = np.select(
        [table.equivalent & (table.p_difference < .05), table.equivalent, table.p_difference < .05],
        ["small change", "stable", "changed"], "inconclusive")
    table.to_csv(OUT / "prompt_stability.csv", index=False)

    profile = table.groupby(["version", "model"]).apply(
        lambda g: np.corrcoef(g.d_version, g.d_current)[0, 1], include_groups=False).rename("profile_r")
    summary = table.groupby("version", sort=False).verdict.value_counts().unstack(fill_value=0)
    summary["profile_r_median"] = profile.groupby("version").median()
    summary["mean_abs_difference"] = table.groupby("version").difference.apply(lambda d: d.abs().mean())
    summary.round(2).to_csv(OUT / "prompt_stability_summary.csv")
    print(summary.round(2).to_string())

    versions = list(dict.fromkeys(table.version))
    models = sorted(set(table.model), key=model_sort_key)
    fig, axes = plt.subplots(1, len(versions), figsize=(8.5 * len(versions), 1.6 + .32 * len(models)), dpi=180,
                             gridspec_kw=dict(wspace=.12))
    for ax, version in zip(axes, versions):
        t = table[table.version == version].set_index(["model", "condition", "environment"])
        cell = lambda m, k, col: t.loc[(m, *k), col] if (m, *k) in t.index else np.nan
        values = np.array([[cell(m, k, "difference") for k in TESTS] for m in models])
        pvalues = np.array([[cell(m, k, "p_difference") for k in TESTS] for m in models])
        marks = [["≈" if bool(cell(m, k, "equivalent")) else "" for k in TESTS] for m in models]
        labels = [m.split(" | ")[0].split("/")[-1].replace("-Instruct", "") for m in models]
        image = draw(ax, values, pvalues, marks, labels, f"{VERSIONS[version].split(':')[0]} vs current prompt", 60)
        for i, m in enumerate(models):  # profile correlation, right of each row
            ax.text(len(TESTS) - .4, i, f"r = {profile[(version, m)]:.2f}", va="center", fontsize=8)
        if ax is not axes[0]:
            ax.set_yticks([])
    fig.colorbar(image, ax=axes, orientation="horizontal", fraction=.04, pad=.1,
                 label=f"d under the other prompt − d under the current prompt (rating points); "
                       f"* Welch p < .05 (changed), ≈ TOST within ±{args.margin:g} (stable); r = profile correlation")
    fig.suptitle("Prompt stability, animation (pure video, T = 1, n = 22): does the wording change each model's effects?",
                 fontsize=12, x=.02, ha="left")
    for fmt in ("png", "pdf"):
        fig.savefig(OUT / f"prompt_stability.{fmt}", bbox_inches="tight")
    print(f"Wrote {OUT / 'prompt_stability.png'}")


if __name__ == "__main__":
    main()
