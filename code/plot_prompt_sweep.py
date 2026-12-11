"""Ceiling / floor prompt search on the clear controls (Yair's point 4): the rating prompt variants of
feed_experiment.RATING_PROMPTS / test_gesture_omni.RATING_PROMPTS on the version where the meaning is given in words
(the paraphrase version in both studies; on disk gesture's is speech_text). v2 = the default "To what degree do you infer the following?".
Per variant: each model's mean clear-true (x) against clear-false (y) rating (ideal = star at (100, 0)), only models
run with every variant. Prints per variant the mean over models, the true - false gap, and the share of answers at
the ceiling (clear true >= 90) and floor (clear false <= 10).
Output: results/sanity_checks/{animation,gesture}_prompt_sweep.{png,pdf}
"""
import matplotlib.pyplot as plt

import plot_versions as pv
from plot_sanity_checks import label

FOLDERS = {"animation": "clear_controls_paraphrase", "gesture": "clear_controls_speech_text"}
VARIANTS = {"v2": "", "likely": "_likely", "truefalse": "_truefalse", "three-point": "_three-point",
            "according": "_according", "extremes": "_extremes", "repeat": "_repeat"}
PROMPTS = ('v2:        "To what degree do you infer the following?"  0 = not suggested at all, 100 = very strongly suggested\n'
           'likely:    "How likely is it that the following is true?"  0 = certainly false, 100 = certainly true\n'
           'truefalse: "Based on the video, is the following statement true or false?"  0 = definitely false, 100 = definitely true\n'
           'three-point: "To what degree do you infer the following?"  0 = the video shows that it is false,\n'
           '             50 = the video does not say, 100 = the video shows that it is true\n'
           'according: "According to the video, is the following true?"  0 = no, 100 = yes\n'
           'extremes:  "Based on the video, is the following statement true or false?"  100 = true, 0 = false,\n'
           '           use a number in between only if the video does not make it clear\n'
           'repeat:    "Is the following true, according to the video?"  0 = false, 100 = true; first write down\n'
           '           what the video says, word for word, then the number on the last line')
COLOURS = {"v2": "#4c78a8", "likely": "#f58518", "truefalse": "#54a24b", "three-point": "#b279a2",
           "according": "#e45756", "extremes": "#72b7b2", "repeat": "#9d755d"}


def main():
    for study, folder in FOLDERS.items():
        pv.STUDIES[study]["versions"] = {v: folder + s for v, s in VARIANTS.items()}
        data = pv.load(study)
        variants = [v for v in VARIANTS if v in set(data.version)]
        # Models run with every variant; "repeat" (models often give no number) shows whichever of them it kept.
        shared = set.intersection(*(set(data[data.version == v].model) for v in variants if v != "repeat"))
        data = data[data.model.isin(shared)]
        means = data.groupby(["version", "model", "statement_type"]).score.mean().unstack()
        cols = min(4, len(variants))
        rows = -(-len(variants) // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 4.8 * rows), dpi=180, sharey=True, squeeze=False)
        for ax in axes.flat[len(variants):]:
            ax.axis("off")
        for ax, variant in zip(axes.flat, variants):
            m = means.loc[variant]
            ax.plot([0, 100], [0, 100], color="#999999", linestyle="--", linewidth=.8)
            ax.scatter(m.clear_true, m.clear_false, s=28, color=COLOURS[variant], edgecolor="white", linewidth=.8,
                       zorder=3)
            ax.scatter([100], [0], marker="*", s=120, color="#444444", zorder=3)
            pv.label_points(ax, m.clear_true, m.clear_false, m.index)
            ax.set_xlim(0, 105)
            ax.set_ylim(-3, 100)
            ax.set_aspect("equal")
            ax.set_title(f"{variant}: gap {(m.clear_true - m.clear_false).mean():.0f}", fontsize=10, loc="left")
            ax.set_xlabel("mean clear-true rating (ideal 100)", fontsize=8)
            ax.grid(alpha=.25)
        for row in axes:
            row[0].set_ylabel("mean clear-false rating (ideal 0)", fontsize=8)
        fig.suptitle(f"{study.title()} clear controls on the paraphrase "
                     f"version by rating prompt ({len(shared)} models; star = ideal, dashed = no difference)",
                     fontsize=11, x=.02, ha="left")
        fig.tight_layout()
        pv.number_points(fig, axes)
        fig.text(.01, 1.0, PROMPTS, fontsize=8, va="bottom", ha="left", family="monospace",
                 bbox=dict(boxstyle="round,pad=.5", facecolor="#f4f4f4", edgecolor="#cccccc"))
        out = pv.OUT.with_name(f"{study}_prompt_sweep")
        for fmt in ("png", "pdf"):
            fig.savefig(out.with_suffix(f".{fmt}"), bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out}.png/.pdf")
        true, false = data[data.statement_type == "clear_true"], data[data.statement_type == "clear_false"]
        table = means.groupby("version").mean().reindex(variants)
        table["gap"] = table.clear_true - table.clear_false
        table["true>=90 %"] = true.groupby("version").score.apply(lambda s: 100 * (s >= 90).mean())
        table["false<=10 %"] = false.groupby("version").score.apply(lambda s: 100 * (s <= 10).mean())
        print(f"{study} ({len(shared)} models: {', '.join(sorted(label(m) for m in shared))})")
        print(table.round(0).to_string())
        print((means.clear_true - means.clear_false).unstack(0)[variants].rename(index=label).round(0).to_string(), "\n")


if __name__ == "__main__":
    main()
