"""
Incremental skew — Restaurants & Cafes, GPT-5.4-mini.
2 rows x 5 cols: top row = GT (green), bottom row = Predicted (blue).
Columns: alpha = 0.00, 0.25, 0.50, 0.75, 1.00.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path

ROOT    = Path(__file__).parent.parent
BASE    = ROOT / "exp_incremental_skew" / "results" / "gpt-5.4-mini" / "restaurants_cafes"
ALPHAS  = [0.00, 0.25, 0.50, 0.75, 1.00]

GT_COLOR        = "#B5D99C"
PRED_COLOR      = "#2E78D2"
COL_FONTSIZE    = 46
TICK_FONTSIZE   = 22
XTICK_FONTSIZE  = 38
SMAPE_FONTSIZE  = 34
LEGEND_FONTSIZE = 40
YLABEL_FONTSIZE = 28
Y_MAX_GT        = 27
Y_MAX_PRED      = 27
BAR_WIDTH       = 0.5


def normalise(predicted, topics):
    filled = {t: predicted.get(t, 0) for t in topics}
    total  = sum(filled.values())
    return {t: v / total * 100 for t, v in filled.items()} if total > 0 else {t: 10 for t in topics}


def compute_smape(results, topics):
    vals = []
    for r in results:
        gt   = r["ground_truth"]
        norm = normalise(r["predicted_percentages"], topics)
        sv   = []
        for t in topics:
            a, f = gt[t], norm[t]
            d = (abs(a) + abs(f)) / 2
            sv.append(abs(f - a) / d if d > 0 else 0)
        vals.append(sum(sv) / len(sv) * 100)
    return sum(vals) / len(vals)


def load_alpha(alpha):
    label   = f"alpha_{alpha:.2f}".replace(".", "_")
    data    = json.loads((BASE / f"{label}_results.json").read_text())
    results = data["results"]
    topics  = list(results[0]["ground_truth"].keys())
    gt      = np.array([results[0]["ground_truth"][t] for t in topics])
    matrix  = np.array([[normalise(r["predicted_percentages"], topics)[t] for t in topics] for r in results])
    smape   = compute_smape(results, topics)
    return topics, gt, matrix.mean(axis=0), matrix.std(axis=0), smape


def style_ax(ax, x, labels, y_max):
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=55, ha="right",
                       fontsize=XTICK_FONTSIZE, fontweight="bold")
    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
    for lbl in ax.get_yticklabels():
        lbl.set_fontweight("bold")
    ax.set_ylim(0, y_max)
    ax.set_yticks(np.arange(0, y_max + 1, 4))
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)


def main():
    fig, axes = plt.subplots(2, 5, figsize=(5 * 14, 2 * 8))
    plt.subplots_adjust(wspace=0.15, hspace=0.2)

    for col, alpha in enumerate(ALPHAS):
        topics, gt, pred_means, pred_stds, smape = load_alpha(alpha)
        labels = [t.replace("_", " ").title() for t in topics]
        x = np.arange(len(topics))

        # Top row: Ground Truth (no x-axis labels)
        ax_top = axes[0, col]
        ax_top.bar(x, gt, BAR_WIDTH, color=GT_COLOR, zorder=3)
        style_ax(ax_top, x, labels, Y_MAX_GT)
        ax_top.set_xticklabels([], rotation=0)
        ax_top.set_title(f"α = {alpha:.2f}", fontsize=COL_FONTSIZE, fontweight="bold", pad=50)
        ax_top.text(0.5, 1.02, f"SMAPE = {smape:.1f}%",
                    transform=ax_top.transAxes,
                    ha="center", va="bottom",
                    fontsize=SMAPE_FONTSIZE, fontweight="bold")

        # Bottom row: Predicted
        ax_bot = axes[1, col]
        ax_bot.bar(x, pred_means, BAR_WIDTH, color=PRED_COLOR,
                   yerr=pred_stds, capsize=5,
                   error_kw={"elinewidth": 2.0, "ecolor": "#222"}, zorder=3)
        style_ax(ax_bot, x, labels, Y_MAX_PRED)

    axes[0, 0].set_ylabel("% of Reviews", fontsize=YLABEL_FONTSIZE, fontweight="bold")
    axes[1, 0].set_ylabel("% of Reviews", fontsize=YLABEL_FONTSIZE, fontweight="bold")

    legend_handles = [
        Patch(facecolor=GT_COLOR,   label="Ground truth"),
        Patch(facecolor=PRED_COLOR, label="Predicted"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        prop={"weight": "bold", "size": LEGEND_FONTSIZE},
        bbox_to_anchor=(0.5, 1.04),
        handlelength=2.2,
        columnspacing=3.5,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = Path(__file__).parent / "incremental-skew-restaurants-plot.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
