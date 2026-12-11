"""Clear controls on edited versions of the gesture and animation videos (Yair's ceiling / floor check).

Gesture (make_gesture_versions.py): original (speech + gesture, with the mask note as in the main runs), paraphrase
  (each gesture replaced by its words on screen), blank (each gesture replaced by the frozen frame before it).
Animation (make_animation_versions.py, pure video): original, paraphrase (each animation slide replaced by a text
  slide with what it means in the story, e.g. "punch the bag once", the counterpart of gesture's paraphrase),
  blank (a blank slide).
Anchor (normalized and share plots): paraphrase in both studies.

<study>_versions_heatmap: mean clear-true and clear-false rating per model x inference type, one row per version
  (bottom row of each panel = mean over models). Ideal: true 100, false 0.
<study>_versions_normalized: each model's ratings rescaled by its own anchor-version ratings
  (0 = its mean clear-false rating there, 100 = its mean clear-true rating there), mean over stories +/- SEM.
  A model that gets as much from the gesture / animation as from its words scores 100 (true) and 0 (false).
<study>_versions_raw: mean raw rating per model, version and statement type (mean over stories +/- SEM).
<study>_versions_scatter: per version, each model's mean clear-true (x) against clear-false (y) rating; ideal = bottom
  right (100, 0), the diagonal = no difference between true and false.
Every figure starts with examples (EXAMPLES): one box per inference type with the slot, its paraphrase and the two
  control statements.
<study>_versions_share: clear-true only, 100 x (original - blank) / (anchor - blank) per model on its mean ratings:
  how much of what the words add over the blank version the gesture / animation itself adds (0 = nothing, 100 = all).
  Not for clear false: the anchor and blank barely differ there, so the ratio is noise.
Models are ranked best first by their clear-true minus clear-false gap on the original version.
Gesture runs at the frame rate set by GESTURE_FPS in plot_sanity_checks.py.
Output: results/sanity_checks/{gesture,animation}_versions_{heatmap,normalized,share,raw,scatter}.{png,pdf}
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_model_barcharts import model_sort_key
from plot_sanity_by_type import TYPES, add_type, heatmap
from plot_sanity_checks import GESTURE_FPS, OUT, ROOT, label, leading_score, read

STUDIES = {
    "gesture": dict(folder=ROOT / "results" / "gesture" / "inference", suffix=GESTURE_FPS, pattern="*_ratings.jsonl",
                    anchor="paraphrase", versions={"blank": "clear_controls_blank",
                                                      "original": "clear_controls",  # with the mask note, as the main runs
                                                      "paraphrase": "clear_controls_speech_text"}),
    "animation": dict(folder=ROOT / "results" / "animation" / "inference", suffix="", anchor="paraphrase",
                      pattern="*_pure_video_ratings.jsonl", versions={"blank": "clear_controls_blank",
                                                                      "original": "clear_controls",
                                                                      "paraphrase": "clear_controls_paraphrase"}),
}
KINDS = {"clear_true": "Clear true", "clear_false": "Clear false"}
COLOURS = {"clear_true": "#4c78a8", "clear_false": "#e45756"}
SHORT = {"Homogeneity": "Homogeneity", "Presupposition": "Presup-\nposition", "Scalar implicature": "Scalar\nimplicature",
         "Supplement": "Supplement", "Iconicity": "Iconicity"}
EXAMPLES = {  # per study: a header on the versions, then one story per inference type:
    # (type, the sentence around the slot ___, the paraphrase, clear true, clear false)
    "gesture": ("Gesture examples. ___ = the gesture slot.  blank: the frame before the gesture, held still.  "
                "original: the silent gesture.  paraphrase: the gesture's words written on screen.",
                [("Homogeneity", "...Sam will find ___ and ___. Sam will ___.", "take the coins",
                  "Sam will take the coins.", "Sam will not take the coins."),
                 ("Presupposition", "...they worry that: None of their friends will ___.", "turn the wheel",
                  "Blake and Diane worry that none of their friends will turn the wheel.",
                  "Blake and Diane worry that none of their friends will turn their heads."),
                 ("Scalar implicature", "...Today, at the next mile marker, he will ___.", "turn the wheel",
                  "At the next mile marker, John will turn the wheel.",
                  "At the next mile marker, John will not turn the wheel at all."),
                 ("Supplement", "If June bugs a classmate today -- ___, she will get a detention.",
                  "which will involve hitting her",
                  "If June bugs a classmate today, which will involve hitting, she will get a detention.",
                  "If June bugs a classmate today, which will involve hitting, she won't get a detention."),
                 ("Iconicity", "...he will ___. (gesture: turning a SMALL wheel)", "turn the small wheel",
                  "The wheel is small.", "The wheel is large.")]),
    "animation": ("Animation examples. ___ = the animation slide.  blank: an empty slide.  original: the animation.  "
                  "paraphrase: a text slide saying what it means.",
                  [("Homogeneity", "Lucas will... ___ (blue spot on the stars)", "laser the stars",
                    "Lucas will laser the stars.", "Lucas will not laser the stars."),
                   ("Presupposition", "None of the union representatives' antennae will... ___ (bar turns blue)",
                    "turn blue", "Jane says that none of the union representatives will go into a meditative state.",
                    "Jane says that none of the union representatives will go into a hyperactive state."),
                   ("Scalar implicature", "This week, John will... ___ (1 flash)", "punch the bag once",
                    "This week, John will punch.", "This week, John will not punch at all."),
                   ("Supplement", "If Cheryl annoys a friend today ___ (pink spot) she's going to get a detention.",
                    "which will involve a pink laser",
                    "If Cheryl annoys a friend today, which involves flashing a laser, she's going to get a detention.",
                    "If Cheryl annoys a friend today, which involves flashing a laser, she won't get a detention.")]),
}
MIN_GAP = 20  # anchor-version true - false gap below which the normalization is flagged as unstable
MIN_LIFT = 10  # clear-true anchor - blank difference below which the share is left out


def load(study):
    spec, frames = STUDIES[study], []
    for version, folder in spec["versions"].items():
        paths = sorted((spec["folder"] / f"{folder}{spec['suffix']}").glob(spec["pattern"]))
        if paths:
            rows = read(paths)
            rows["score"] = rows.response.map(leading_score)
            rows = rows.drop_duplicates(["model", "source_video", "statement_type"], keep="last")  # latest rerun
            # Drop a model's version if under 90% of its answers are a plain number (e.g. Qwen3.8-27B answers
            # "15005/28" when part of it is offloaded to the CPU on a 44 GB GPU).
            # The "repeat" prompt asks for the words first, so there it counts answers that end in a number.
            clean = (rows.score.notna() if version == "repeat" else
                     rows.response.fillna("").str.fullmatch(r"\s*\d{1,3}\s*")).groupby(rows.model).mean()
            for model in clean.index[clean < .9]:
                print(f"{study} {version}: leaving out {model} ({clean[model]:.0%} usable answers)")
            rows = rows[rows.model.isin(clean.index[clean >= .9])]
            rows = rows.dropna(subset=["score"])
            frames.append(rows[["model", "source_video", "statement_type", "score"]].assign(version=version))
    return add_type(pd.concat(frames))


def ranked(data):
    """Models best first: biggest clear-true minus clear-false gap on the original version (as in sanity_checks)."""
    means = data[data.version == "original"].groupby(["model", "statement_type"]).score.mean().unstack()
    gap = (means.clear_true - means.clear_false).loc[sorted(means.index, key=model_sort_key)]
    return list(gap.sort_values(ascending=False, kind="stable").index)


def plot_heatmaps(study, data):
    versions = [v for v in STUDIES[study]["versions"] if v in set(data.version)]
    models = ranked(data)
    types = [t for t in TYPES.values() if t in set(data.type)]
    counts = data.groupby("type").source_video.nunique()
    columns = [f"{SHORT[t]}\n(n={counts[t]})" for t in types] + ["All"]
    fig, axes = plt.subplots(len(versions), 2, figsize=(15, (1.1 + .42 * len(models)) * len(versions)), dpi=180,
                             squeeze=False)
    for row, version in zip(axes, versions):
        for ax, (kind, kind_label) in zip(row, KINDS.items()):
            frame = data[(data.version == version) & (data.statement_type == kind)]
            table = frame.pivot_table(index="model", columns="type", values="score").reindex(index=models, columns=types)
            table["All"] = frame.groupby("model").score.mean()
            heatmap(ax, table, columns, f"{version}: {kind_label.lower()} (ideal {100 if kind == 'clear_true' else 0})",
                    "mean rating (0-100)", vmin=0)
    fig.suptitle(f"{study.title()} clear controls by video version: mean rating per model and inference type",
                 fontsize=12, x=.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .985))
    save(fig, f"{study}_versions_heatmap")


def plot_normalized(study, data):
    anchor = STUDIES[study]["anchor"]
    if anchor not in set(data.version):
        print(f"{study}: no {anchor} version yet, skipping the normalized plot")
        return
    anchors = data[data.version == anchor].groupby(["model", "statement_type"]).score.mean().unstack()
    models = [m for m in ranked(data) if m in anchors.index][::-1]  # best model on top
    data = data[data.model.isin(anchors.index)].copy()
    low, high = data.model.map(anchors.clear_false), data.model.map(anchors.clear_true)
    data["normalized"] = 100 * (data.score - low) / (high - low)
    versions = [v for v in STUDIES[study]["versions"] if v in set(data.version) and v != anchor]
    stable = anchors.index[anchors.clear_true - anchors.clear_false >= MIN_GAP]
    data.loc[~data.model.isin(stable), "normalized"] = np.nan  # no bars for models whose anchors are too close
    stats = data.groupby(["version", "model", "statement_type"]).normalized.agg(["mean", "sem"])
    lowest, highest = (stats["mean"] - stats["sem"].fillna(0)).min(), (stats["mean"] + stats["sem"].fillna(0)).max()
    fig, axes = plt.subplots(1, len(versions), figsize=(4.6 * len(versions) + 1.5, 1.2 + .48 * len(models)), dpi=180,
                             sharey=True, squeeze=False)
    y = np.arange(len(models))
    for ax, version in zip(axes[0], versions):
        for k, (kind, kind_label) in enumerate(KINDS.items()):
            s = stats.xs((version, kind), level=("version", "statement_type")).reindex(models)
            ax.barh(y + (.2 if k == 0 else -.2), s["mean"], .38, xerr=s["sem"], capsize=2, color=COLOURS[kind],
                    label=kind_label)
            for yi, m, e in zip(y + (.2 if k == 0 else -.2), s["mean"], s["sem"].fillna(0)):
                if np.isnan(m):
                    continue
                ax.text(m + e + 3 if m >= 0 else m - e - 3, yi, f"{m:.0f}", va="center",
                        ha="left" if m >= 0 else "right", fontsize=7)
        for x in (0, 100):
            ax.axvline(x, color="#444444", linestyle="--" if x else "-", linewidth=.9)
        ax.set_xlim(min(-60, lowest - 40), max(160, highest + 40))
        ax.set_title(version, fontsize=10, loc="left")
        ax.set_xlabel(f"rating rescaled by the {anchor} version\n(0 = its clear false, 100 = its clear true)", fontsize=8)
        ax.grid(axis="x", alpha=.25)
    names = [f"{label(m)}\n({anchor}: true {anchors.clear_true[m]:.0f}, false {anchors.clear_false[m]:.0f})"
             + (f"\nnot rescaled: gap < {MIN_GAP}" if m not in stable else "")
             for m in models]
    axes[0, 0].set_yticks(y, names, fontsize=8)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"{study.title()} clear controls, normalized per model by its {anchor} version (mean over stories ± SEM)",
                 fontsize=11, x=.02, ha="left")
    fig.tight_layout()
    save(fig, f"{study}_versions_normalized")


def plot_share(study, data):
    anchor = STUDIES[study]["anchor"]
    means = data[data.statement_type == "clear_true"].groupby(["model", "version"]).score.mean().unstack()
    if not {"original", "blank", anchor} <= set(means.columns):
        print(f"{study}: needs original, blank and {anchor}, skipping the share plot")
        return
    means = means.dropna(subset=["original", "blank", anchor])
    models = [m for m in ranked(data) if m in means.index][::-1]  # best model on top
    means = means.reindex(models)
    lift = means[anchor] - means.blank
    share = (100 * (means.original - means.blank) / lift).where(lift >= MIN_LIFT)
    fig, ax = plt.subplots(figsize=(7.5, 1.2 + .48 * len(models)), dpi=180)
    y = np.arange(len(models))
    ax.barh(y, share, .6, color=COLOURS["clear_true"])
    for yi, v in zip(y, share):
        if not np.isnan(v):
            ax.text(v + 3 if v >= 0 else v - 3, yi, f"{v:.0f}", va="center", ha="left" if v >= 0 else "right", fontsize=7)
    for x in (0, 100):
        ax.axvline(x, color="#444444", linestyle="--" if x else "-", linewidth=.9)
    ax.set_xlim(min(-40, share.min() - 30), max(160, share.max() + 30))
    ax.set_yticks(y, [f"{label(m)}\n(blank {means.blank[m]:.0f}, original {means.original[m]:.0f}, {anchor} {means[anchor][m]:.0f})"
                      + (f"\nleft out: {anchor} - blank < {MIN_LIFT}" if np.isnan(share[m]) else "") for m in models],
                  fontsize=8)
    ax.set_xlabel(f"100 x (original - blank) / ({anchor} - blank), clear-true mean ratings\n"
                  f"(0 = original no better than blank, 100 = as good as {anchor})", fontsize=8)
    ax.grid(axis="x", alpha=.25)
    ax.set_title(f"{study.title()}: share of the {anchor} version's gain over blank that the original version gets (clear true)",
                 fontsize=10, loc="left")
    fig.tight_layout()
    save(fig, f"{study}_versions_share")


VERSION_COLOURS = {"blank": "#bab0ac", "original": "#4c78a8", "paraphrase": "#f58518"}



def plot_raw(study, data):
    """Mean raw rating per model, one panel per statement type, one bar per version (mean over stories +/- SEM)."""
    anchor = STUDIES[study]["anchor"]
    versions = sorted(set(data.version), key=lambda v: (v != "blank", v != "original", v == anchor))  # anchor last
    models = ranked(data)[::-1]  # best model on top
    stats = data.groupby(["statement_type", "version", "model"]).score.agg(["mean", "sem"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 1.2 + .6 * len(models)), dpi=180, sharey=True)
    y, width = np.arange(len(models)), .8 / len(versions)
    for ax, (kind, kind_label) in zip(axes, KINDS.items()):
        for k, version in enumerate(versions):
            s = stats.xs((kind, version), level=("statement_type", "version")).reindex(models)
            offset = (len(versions) - 1 - k - (len(versions) - 1) / 2) * width  # first version on top
            ax.barh(y + offset, s["mean"], width * .95, xerr=s["sem"], capsize=1.5, label=version,
                    color=VERSION_COLOURS[version], error_kw=dict(linewidth=.7))
            for yi, m, e in zip(y + offset, s["mean"], s["sem"].fillna(0)):
                if not np.isnan(m):
                    ax.text(m + e + 1.5, yi, f"{m:.0f}", va="center", fontsize=6)
        ax.set_xlim(0, 108)
        ax.set_title(f"{kind_label} (ideal {100 if kind == 'clear_true' else 0})", fontsize=10, loc="left")
        ax.set_xlabel("mean rating (0-100)", fontsize=8)
        ax.grid(axis="x", alpha=.25)
    axes[0].set_yticks(y, [label(m) for m in models], fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(handles, labels, frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"{study.title()} clear controls by video version: mean rating per model (mean over stories ± SEM)",
                 fontsize=11, x=.02, ha="left")
    fig.tight_layout()
    save(fig, f"{study}_versions_raw")


def plot_scatter(study, data):
    versions = [v for v in STUDIES[study]["versions"] if v in set(data.version)]
    fig, axes = plt.subplots(1, len(versions), figsize=(4.4 * len(versions), 4.8), dpi=180, sharey=True)
    scatter_row(axes, data, versions)
    fig.suptitle(f"{study.title()} clear controls: clear true against clear false per model "
                 f"(star = ideal, dashed = no difference)", fontsize=11, x=.02, ha="left")
    fig.tight_layout()
    number_points(fig, axes)
    save(fig, f"{study}_versions_scatter")


def plot_scatter_grid(datas):
    """2 x 3: gesture (top) and animation (bottom), versions blank / original / paraphrase."""
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 9.8), dpi=180, sharex=True, sharey=True)
    for row, (study, data) in zip(axes, datas.items()):
        scatter_row(row, data, list(STUDIES[study]["versions"]))
        row[0].annotate(study.title(), (-.3, .5), xycoords="axes fraction", rotation=90, va="center", fontsize=12,
                        fontweight="bold")
    for ax in axes[0]:
        ax.set_xlabel("")
    fig.suptitle("Clear controls: clear true against clear false per model (star = ideal, dashed = no difference)",
                 fontsize=11, x=.02, ha="left")
    fig.tight_layout()
    number_points(fig, axes)
    add_examples(fig, datas)
    out = OUT.with_name("versions_scatter_2x3")
    for fmt in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{fmt}"), bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}.png/.pdf")


HATCHES = ["", "///", "...", "xxx", "\\\\\\"]  # one per inference type, in TYPES order


def plot_type_bars(datas):
    """2 x 2: study (rows) x clear true / clear false (columns). Per version one bar per inference type (hatched):
    mean over models +/- SEM, dots = each model's mean."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=180, sharey=True)
    for row, (study, data) in zip(axes, datas.items()):
        data = add_type(data)
        types = [t for t in TYPES.values() if t in set(data.type)]
        versions = list(STUDIES[study]["versions"])
        means = data.groupby(["statement_type", "version", "type", "model"]).score.mean()
        width = .8 / len(types)
        for ax, (kind, kind_label) in zip(row, KINDS.items()):
            for i, version in enumerate(versions):
                for j, t in enumerate(types):
                    m = means.get((kind, version, t))
                    if m is None:
                        continue
                    x = i + (j - (len(types) - 1) / 2) * width
                    ax.bar(x, m.mean(), width * .92, yerr=m.sem(), capsize=1.5, color=VERSION_COLOURS[version],
                           hatch=HATCHES[j], edgecolor="white", linewidth=0, error_kw=dict(linewidth=.7))
                    ax.scatter(x + np.linspace(-.25, .25, len(m)) * width, m, s=6, color="#222222", zorder=3,
                               linewidth=0)
            ax.set_xticks(range(len(versions)), versions, fontsize=9)
            ax.set_ylim(0, 105)
            ax.set_title(f"{study.title()}: {kind_label.lower()} (ideal {100 if kind == 'clear_true' else 0})",
                         fontsize=10, loc="left")
            ax.grid(axis="y", alpha=.25)
        row[0].set_ylabel("mean rating (0-100)", fontsize=8)
    from matplotlib.patches import Patch

    handles = [Patch(facecolor="#bbbbbb", hatch=h, edgecolor="white", label=t) for h, t in zip(HATCHES, TYPES.values())]
    handles.append(plt.Line2D([], [], marker="o", linestyle="", markersize=3, color="#222222", label="one model"))
    fig.legend(handles=handles, ncol=len(handles), frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(.02, .955))
    fig.suptitle("Clear controls by inference type and video version (bar = mean over models ± SEM, dot = one model)",
                 fontsize=11, x=.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .93))
    add_examples(fig, datas)
    out = OUT.with_name("versions_by_type_bars")
    for fmt in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{fmt}"), bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}.png/.pdf")


def scatter_row(axes, data, versions):
    means = data.groupby(["version", "model", "statement_type"]).score.mean().unstack()
    for ax, version in zip(axes, versions):
        m = means.loc[version]
        ax.plot([0, 100], [0, 100], color="#999999", linestyle="--", linewidth=.8)
        ax.scatter(m.clear_true, m.clear_false, s=28, color=VERSION_COLOURS[version], edgecolor="white", linewidth=.8,
                   zorder=3)
        ax.scatter([100], [0], marker="*", s=120, color="#444444", zorder=3)
        label_points(ax, m.clear_true, m.clear_false, m.index)
        ax.set_xlim(0, 105)
        ax.set_ylim(-3, 100)
        ax.set_aspect("equal")
        ax.set_title(version, fontsize=10, loc="left")
        ax.set_xlabel("mean clear-true rating (ideal 100)", fontsize=8)
        ax.grid(alpha=.25)
    axes[0].set_ylabel("mean clear-false rating (ideal 0)", fontsize=8)


def label_points(ax, x, y, models):
    """Remember which model each dot is; number_points() labels them once the figure layout is final."""
    ax.point_labels = (list(models), list(x), list(y))


def number_points(fig, axes):
    """Label each dot with a model number (same number in every panel) and add the model key on the right."""
    from adjustText import adjust_text

    axes = [ax for ax in np.ravel(axes) if hasattr(ax, "point_labels")]
    models = sorted({m for ax in axes for m in ax.point_labels[0]}, key=model_sort_key)
    number = {m: i + 1 for i, m in enumerate(models)}
    for ax in axes:
        ms, x, y = ax.point_labels
        texts = [ax.text(a, b, str(number[m]), fontsize=10, fontweight="bold") for a, b, m in zip(x, y, ms)]
        adjust_text(texts, x=x, y=y, ax=ax, expand=(1.3, 1.6), iter_lim=2000,
                    arrowprops=dict(arrowstyle="-", color="#999999", linewidth=.4))
    fig.text(1.0, .5, "\n".join(f"{number[m]:>2}  {label(m)}" for m in models), fontsize=10, va="center",
             ha="left", family="monospace", bbox=dict(boxstyle="round,pad=.5", facecolor="white", edgecolor="#cccccc"))


def add_examples(fig, studies, fontsize=8):
    """Above the figure, per study (first study on top): a header line, then one box per inference type side by side."""
    import textwrap

    width_in, height_in = fig.get_size_inches()
    line = fontsize * 1.3 / 72 / height_in  # one text line in figure fraction
    y = 1.01
    for study in reversed(list(studies)):
        header, items = EXAMPLES[study]
        items = sorted(items, key=lambda item: list(TYPES.values()).index(item[0]))  # paper order
        chars = int(width_in * 72 / len(items) / (.52 * fontsize)) - 4  # characters per line in one box
        wrap = lambda prefix, text: textwrap.fill(text, chars, initial_indent=prefix, subsequent_indent="   ")
        boxes = ["\n".join([wrap("", sentence), wrap("paraphrase: ", f'"{words}"'),
                            wrap("true: ", f'"{true}"'), wrap("false: ", f'"{false}"')])
                 for kind, sentence, words, true, false in items]
        top = y + (max(b.count("\n") for b in boxes) + 1 + 1.2) * line  # tallest box + its padding
        for k, ((kind, *_), text) in enumerate(zip(items, boxes)):
            x = .01 + k * .98 / len(items)
            fig.text(x, top, text, fontsize=fontsize, va="top", ha="left", linespacing=1.3,
                     bbox=dict(boxstyle="round,pad=.5", facecolor="#f4f4f4", edgecolor="#cccccc"))
            fig.text(x - .004, top + .9 * line, kind, fontsize=fontsize + 1, va="bottom", ha="left", fontweight="bold")
        y = top + 2.6 * line
        header = textwrap.fill(header, int(width_in * 72 / (.52 * (fontsize + 1))))
        fig.text(.01, y, header, fontsize=fontsize + 1, va="bottom", ha="left", style="italic")
        y += (header.count("\n") + 1 + 1.5) * line


def save(fig, stem):
    out = OUT.with_name(stem)
    add_examples(fig, [stem.split("_")[0]])
    for fmt in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{fmt}"), bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}.png/.pdf")


def main():
    datas = {}
    for study in STUDIES:
        data = load(study)
        data = data[~data.model.str.endswith("-FP8")]  # 8-bit Omni-30B only ran the prompt sweep (plot_prompt_sweep.py)
        plot_heatmaps(study, data)
        plot_normalized(study, data)
        plot_share(study, data)
        plot_raw(study, data)
        plot_scatter(study, data)
        datas[study] = data
    plot_scatter_grid(datas)
    plot_type_bars(datas)


if __name__ == "__main__":
    main()
