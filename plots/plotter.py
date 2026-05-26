"""
No-summarisation baseline — GPT-5-mini, 4 domains, 2x2 grid.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path

ROOT   = Path(__file__).parent.parent
BASE   = ROOT / "main_exp" / "no_summ_baseline"
MODEL  = "gpt-5-mini"

DOMAINS = [
    ("restaurants_cafes",             "Restaurants & Cafes"),
    ("airlines_flight_experiences",   "Airlines"),
    ("supermarkets_grocery_shopping", "Supermarkets"),
    ("theme_parks_attractions",       "Theme Parks"),
]

GT_COLOR        = "#B5D99C"   # light green (matches reference)
PRED_COLOR      = "#2E78D2"   # slightly darker than the reference blue
COL_FONTSIZE    = 46
TICK_FONTSIZE   = 22
XTICK_FONTSIZE  = 38
SMAPE_FONTSIZE  = 34
LEGEND_FONTSIZE = 40
Y_MAX           = 14
BAR_WIDTH       = 0.36


def compute_smape(results):
    vals = []
    for r in results:
        gt     = r["ground_truth"]
        topics = list(gt.keys())
        pred   = normalise(r["predicted_percentages"], topics)
        sv = []
        for t in topics:
            a, f = gt[t], pred[t]
            d = (abs(a) + abs(f)) / 2
            sv.append(abs(f - a) / d if d > 0 else 0)
        vals.append(sum(sv) / len(sv) * 100)
    return sum(vals) / len(vals)


def normalise(predicted, topics):
    filled = {t: predicted.get(t, 0) for t in topics}
    total  = sum(filled.values())
    return {t: v / total * 100 for t, v in filled.items()} if total > 0 else {t: 100 / len(topics) for t in topics}


def draw_panel(ax, domain_key):
    path    = BASE / f"{domain_key}_results.json"
    data    = json.loads(path.read_text())
    results = data["results"]
    topics  = list(results[0]["ground_truth"].keys())
    smape   = compute_smape(results)

    matrix     = np.array([[normalise(r["predicted_percentages"], topics)[t] for t in topics] for r in results])
    pred_means = matrix.mean(axis=0)
    pred_stds  = matrix.std(axis=0)
    gt_means   = np.array([10.0] * len(topics))

    x = np.arange(len(topics))

    ax.bar(x - BAR_WIDTH / 2, gt_means,   BAR_WIDTH, color=GT_COLOR,   zorder=3)
    ax.bar(x + BAR_WIDTH / 2, pred_means, BAR_WIDTH, color=PRED_COLOR,
           yerr=pred_stds, capsize=5,
           error_kw={"elinewidth": 1.6, "ecolor": "#222"}, zorder=3)

    ax.axhline(y=10, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [t.replace("_", " ").title() for t in topics],
        rotation=55, ha="right", fontsize=XTICK_FONTSIZE, fontweight="bold",
    )

    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
    for lbl in ax.get_yticklabels():
        lbl.set_fontweight("bold")

    ax.set_ylim(0, Y_MAX)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12, 14])

    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)

    return smape


def main():
    fig, axes = plt.subplots(2, 2, figsize=(34, 22), sharey=True)
    plt.subplots_adjust(wspace=0.08, hspace=1.1)

    for idx, (domain_key, domain_label) in enumerate(DOMAINS):
        row, col = divmod(idx, 2)
        ax = axes[row, col]
        smape = draw_panel(ax, domain_key)
        ax.set_title(domain_label, fontsize=COL_FONTSIZE, fontweight="bold", pad=60)
        ax.text(
            0.5, 1.02, f"SMAPE = {smape:.1f}%",
            transform=ax.transAxes,
            ha="center", va="bottom",
            fontsize=SMAPE_FONTSIZE, fontweight="bold",
        )
        if col == 0:
            ax.set_ylabel("% of Reviews", fontsize=SMAPE_FONTSIZE, fontweight="bold", labelpad=10)

    legend_handles = [
        Patch(facecolor=GT_COLOR, label="Ground truth"),
        Patch(facecolor=PRED_COLOR, label="Predicted"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        prop={"weight": "bold", "size": LEGEND_FONTSIZE},
        bbox_to_anchor=(0.5, 1.00),
        handlelength=2.2,
        columnspacing=3.5,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path(__file__).parent / "plot_nosumm_4domains.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()