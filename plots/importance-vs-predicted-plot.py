"""
Importance vs Predicted — Home Cleaning Services & Restaurants & Cafes.
Original format: 2 rows x 2 cols.
Left col: horizontal importance ranking bars (x reversed, rank 1 = longest, red).
Right col: horizontal predicted proportion bars (x 0–26, top predicted in red).
Topics ordered top-to-bottom by importance rank.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT           = Path(__file__).parent.parent.parent
RANKINGS_DIR   = ROOT / "results" / "exp_topic_ranking" / "rankings"
JUDGEMENTS_DIR = ROOT / "experiments" / "exp1_default" / "judgements_with_topic_desc" / "gpt-5.4-mini"
CORR_PATH      = ROOT / "results" / "exp_topic_ranking" / "correlation_results.json"

DOMAINS = [
    ("home_cleaning_services", "Home Cleaning Services"),
    ("restaurants_cafes",      "Restaurants & Cafes"),
]

TOP_COLOR    = "#E53935"
BAR_COLOR    = "#AAAAAA"
TITLE_FS     = 20
TICK_FS      = 14
LABEL_FS     = 38
DOMAIN_FS    = 13
X_MAX_PRED   = 26
N_TOPICS     = 10
BAR_HEIGHT   = 0.55


def load_domain(slug):
    ranking  = json.loads((RANKINGS_DIR / f"{slug}_ranking.json").read_text())
    avg_rank = ranking["avg_rank"]
    topics   = sorted(avg_rank, key=lambda t: avg_rank[t])

    data    = json.loads((JUDGEMENTS_DIR / f"{slug}_results.json").read_text())
    results = data["results"]
    avg_pct, all_vals = {t: 0.0 for t in topics}, {t: [] for t in topics}
    for r in results:
        for t in topics:
            v = r["predicted_percentages"].get(t, 0)
            avg_pct[t] += v
            all_vals[t].append(v)
    n = len(results)
    avg_pct = {t: v / n for t, v in avg_pct.items()}
    stds    = {t: float(np.std(all_vals[t])) for t in topics}

    return topics, avg_rank, avg_pct, stds


def draw_importance(ax, topics, avg_rank):
    n = len(topics)
    y = np.arange(n)
    bar_vals = [11 - avg_rank[t] for t in topics]  # rank 1 → bar length 10, rank 10 → 1

    colors = [TOP_COLOR if i == 0 else BAR_COLOR for i in range(n)]
    ax.barh(y, bar_vals, BAR_HEIGHT, color=colors, zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(
        [t.replace("_", " ").title() for t in topics],
        fontsize=LABEL_FS, fontweight="bold",
    )
    ax.invert_yaxis()
    ax.set_xlim(N_TOPICS + 0.5, 0.5)        # reversed: 10 on left, 1 on right
    ax.set_xticks([10, 8, 6, 4, 2, 1])
    ax.tick_params(axis="x", labelsize=TICK_FS)
    ax.set_xlabel("Importance Rank", fontsize=TICK_FS, fontweight="bold")
    ax.set_title("Importance Ranking", fontsize=TITLE_FS, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)


def draw_predicted(ax, topics, avg_pct, stds):
    n = len(topics)
    y = np.arange(n)
    vals   = [avg_pct[t] for t in topics]
    err    = [stds[t]    for t in topics]
    top_i  = int(np.argmax(vals))

    colors = [TOP_COLOR if i == top_i else BAR_COLOR for i in range(n)]
    ax.barh(y, vals, BAR_HEIGHT, color=colors,
            xerr=err, capsize=3,
            error_kw={"elinewidth": 1.4, "ecolor": "#333"}, zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels([], fontsize=LABEL_FS)
    ax.invert_yaxis()
    ax.set_xlim(0, X_MAX_PRED)
    ax.set_xticks(np.arange(0, X_MAX_PRED + 1, 5))
    ax.tick_params(axis="x", labelsize=TICK_FS)
    ax.set_xlabel("Predicted proportion (%)", fontsize=TICK_FS, fontweight="bold")
    ax.set_title("Predicted Proportion", fontsize=TITLE_FS, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)


def main():
    corr_data = json.loads(CORR_PATH.read_text())["by_domain"]
    n_domains = len(DOMAINS)

    fig, axes = plt.subplots(
        n_domains, 2,
        figsize=(30, n_domains * 8),
        gridspec_kw={"wspace": 0.05, "hspace": 0.4},
    )

    for row, (slug, display) in enumerate(DOMAINS):
        topics, avg_rank, avg_pct, stds = load_domain(slug)
        r_val = corr_data[slug]["spearman_r"]
        p_val = corr_data[slug]["p_value"]

        ax_imp  = axes[row, 0]
        ax_pred = axes[row, 1]

        draw_importance(ax_imp,  topics, avg_rank)
        draw_predicted(ax_pred, topics, avg_pct, stds)

        # Domain label on the left
        ax_imp.set_ylabel(
            f"{display}\n(r={r_val:+.2f})",
            fontsize=DOMAIN_FS, fontweight="bold",
            labelpad=10, rotation=90, va="center",
        )

    out = Path(__file__).parent / "importance-vs-predicted-plot.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
