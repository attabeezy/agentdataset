"""Generate the result-backed data figures used by docs/submission/paper.tex.

Each figure is drawn from a committed CSV under results/, at its final printed
size (one AAAI column, 3.3in wide), with all text at >= 9pt as the AAAI author kit
requires. Text is converted to outlines with Ghostscript, because AAAI forbids
Type 3 and CID/Identity-H fonts (matplotlib embeds TrueType as CID). Run:

    uv run python analysis/paper_figures.py

Colors are the first two categorical slots of the dataviz reference palette
(blue #257de0, orange #f47230; validated for CVD separation). Every series also
differs by hatch, marker, or line style so the figures read in grayscale print.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "submission" / "Figures"

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
COLUMN_IN = 3.3

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "hatch.linewidth": 0.8,
    "legend.frameon": False,
})


def _ghostscript() -> str:
    for name in ("gs", "gswin64c", "mgs"):
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit("Ghostscript (gs, gswin64c or MiKTeX mgs) is required to outline text")


def _save(fig: plt.Figure, name: str) -> None:
    path = FIGURES / name
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.pdf"
        fig.savefig(raw)
        subprocess.run(
            [_ghostscript(), "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite",
             "-dNoOutputFonts", "-dCompatibilityLevel=1.5", f"-sOutputFile={path}", str(raw)],
            check=True,
        )
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def _grid(ax: plt.Axes, axis: str) -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------- Q3 ----
CATEGORY_LABELS = {
    "table_footnotes": "Table footnotes",
    "scientific_notation": "Scientific notation",
    "confidence_intervals": "Confidence intervals",
    "units_mismatch": "Unit mismatches",
    "irrelevant_numbers": "Irrelevant numbers",
    "conflicting_sections": "Conflicting sections",
    "repeated_timepoints": "Repeated time points",
    "multiple_populations": "Multiple populations",
    "sd_vs_se": "SD vs. SE",
    "negated_finding": "Negated findings",
}


def extraction_categories() -> None:
    frame = pd.read_csv(RESULTS / "extraction_challenge_raw_run1.csv")
    if len(frame) != 930 or frame["api_error"].astype(bool).any():
        raise AssertionError("figure requires the complete extraction run 1")
    f1 = frame.groupby(["category", "arm"])["f1"].mean().unstack()
    if set(f1.index) != set(CATEGORY_LABELS):
        raise AssertionError(f"unexpected categories: {sorted(f1.index)}")
    f1 = f1.sort_values("natural_language")  # hardest at the bottom of the read order

    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.75), layout="constrained")
    y = np.arange(len(f1))
    h = 0.38
    ax.barh(y + h / 2, f1["natural_language"], height=h, color=BLUE,
            edgecolor="white", linewidth=0.8, label="Natural prompt")
    ax.barh(y - h / 2, f1["caveman"], height=h, color=ORANGE, hatch="////",
            edgecolor="white", linewidth=0.8, label="Caveman prompt")
    ax.set_yticks(y, [CATEGORY_LABELS[c] for c in f1.index])
    ax.tick_params(axis="y", length=0, colors=TEXT)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", ".25", ".50", ".75", "1"])
    ax.set_xlabel("Mean F1 (5 repetitions per case)")
    ax.spines["left"].set_visible(False)
    _grid(ax, "x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.38, 1.0), ncols=2,
              handlelength=1.2, columnspacing=1.0, borderaxespad=0.2)
    _save(fig, "extraction_categories.pdf")


# --------------------------------------------------------------------- Q4 ----
def iteration_budget() -> None:
    frame = pd.read_csv(RESULTS / "ablation_noise_pivot.csv")
    control = pd.read_csv(RESULTS / "one_shot_noise_matched.csv")
    budgets = [0, 1, 2, 3, 5, 10]
    stats = frame.groupby("iterations")["score"].agg(["mean", "std", "count"]).loc[budgets]
    if set(stats["count"]) != {40} or len(control) != 40:
        raise AssertionError("figure requires 40 paired cells per budget")
    ci = 1.96 * stats["std"] / np.sqrt(stats["count"])
    one_shot = control["score"].mean()

    fig, ax = plt.subplots(figsize=(COLUMN_IN, 1.85), layout="constrained")
    x = np.arange(len(budgets))
    ax.axhline(one_shot, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(x[-1], one_shot - 1.2, f"one-shot at noise 0.02: {one_shot:.1f}",
            ha="right", va="top", color=MUTED)
    ax.errorbar(x, stats["mean"], yerr=ci, color=BLUE, linewidth=2, marker="o",
                markersize=5, markeredgecolor="white", markeredgewidth=1,
                capsize=2.5, elinewidth=1)
    ax.annotate(f"{stats['mean'].iloc[0]:.1f}\n(noise 0.1)", (x[0], stats["mean"].iloc[0]),
                xytext=(8, 0), textcoords="offset points", va="center", color=TEXT)
    ax.annotate(f"{stats['mean'].iloc[3]:.1f}", (x[3], stats["mean"].iloc[3]),
                xytext=(0, 6), textcoords="offset points", ha="center", va="bottom",
                color=TEXT)
    ax.set_xticks(x, [str(b) for b in budgets])
    ax.set_xlabel("Refinement-loop iterations")
    ax.set_ylabel("Mean fidelity")
    ax.set_ylim(55, 106)
    ax.set_yticks([60, 70, 80, 90, 100])
    _grid(ax, "y")
    _save(fig, "iteration_budget.pdf")


# --------------------------------------------------------------------- Q6 ----
def corruption_probe() -> None:
    frame = pd.read_csv(RESULTS / "fidelity_validity_probe_summary.csv")
    series = [("shift_mean", "Mean shifted", BLUE, "o", "-"),
              ("scale_std", "SD scaled", ORANGE, "s", (0, (3, 2)))]
    eps = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]

    def curve(corruption: str, metric: str) -> pd.Series:
        rows = frame.loc[frame["corruption"].eq(corruption) & frame["metric"].eq(metric)]
        values = rows.groupby("epsilon")["mean"].mean()
        if list(values.index) != eps:
            raise AssertionError(f"unexpected epsilons for {corruption}")
        return values

    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_IN, 1.9), layout="constrained")
    panels = [
        (axes[0], "reported_fidelity", "Internal fidelity", (0, 105),
         [0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"]),
        (axes[1], "external_ks_vs_real", "KS to real data", (0, 1.0),
         [0, 0.25, 0.5, 0.75, 1.0], ["0", ".25", ".50", ".75", "1"]),
    ]
    flat = curve("shift_mean", "reported_fidelity")
    if curve("scale_std", "reported_fidelity").round(6).tolist() != flat.round(6).tolist():
        raise AssertionError("caption assumes identical internal fidelity under both corruptions")
    axes[0].text(1.0, flat.iloc[0] - 9, f"both {flat.iloc[0]:.1f}\nat every level",
                 ha="center", va="top", color=TEXT)
    for ax, metric, title, ylim, yticks, ticklabels in panels:
        for corruption, label, color, marker, style in series:
            values = curve(corruption, metric)
            ax.plot(values.index, values.values, color=color, linewidth=2,
                    linestyle=style, marker=marker, markersize=4.5,
                    markeredgecolor="white", markeredgewidth=0.8, label=label)
        ax.set_title(title, loc="left", color=TEXT)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks, ticklabels)
        ax.set_xticks([0, 1, 2])
        ax.set_xlabel("Corruption (SD units)")
        _grid(ax, "y")
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend(handles, labels, loc="upper left", handlelength=2.0,
                   borderaxespad=0.1, labelspacing=0.3)
    _save(fig, "corruption_probe.pdf")


def main() -> int:
    extraction_categories()
    iteration_budget()
    corruption_probe()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
