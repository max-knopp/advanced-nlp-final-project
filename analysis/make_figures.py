"""Figures 2-6 of the paper, written to analysis/figures/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (LABEL, LEVELS, QWEN, REPO, SINGLE_PATH, accuracy, by_level, load_arm, load_pool, mean_tokens,
                    truncated)

OUT = REPO / "analysis" / "figures"
COLUMN, PAGE = 3.03, 6.3  # ACL widths in inches
INK, MUTED, BLUE, YELLOW = "#2b2b2b", "#6b6b6b", "#2a78d6", "#eda100"
COLOR = {"baseline": MUTED, "shortest": BLUE, "random": "#eb6834", "adaptive": "#1baf7a", "min_length": YELLOW,
         "length_matched": "#e87ba4", "longest": "#008300"}
MARKER = {"baseline": "o", "shortest": "o", "random": "s", "adaptive": "^", "min_length": "v",
          "length_matched": "D", "longest": "P"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "legend.fontsize": 6.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3",
    "grid.linewidth": 0.5, "lines.linewidth": 1.1, "lines.markersize": 3.8, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "legend.handletextpad": 0.3, "legend.columnspacing": 0.9})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def level_axis(ax):
    ax.set_xticks(range(5), [f"L{L}" for L in LEVELS])
    ax.set_xlabel("MATH level")
    ax.grid(axis="x", visible=False)


def bars(ax, series, colors, width=0.8):
    w = width / len(series)
    for j, (label, values) in enumerate(series.items()):
        ax.bar(np.arange(5) + (j - (len(series) - 1) / 2) * w, values, width=w * 0.92, color=colors[j], label=label,
               linewidth=0, zorder=2)
    level_axis(ax)
    ax.set_xlim(-0.55, 4.55)


def pool_figure(pool):
    problems = {L: [p for p in pool[0].values() if p["level"] == L] for L in LEVELS}
    base = load_arm(QWEN, "baseline")
    ids = by_level(base)
    fig, axs = plt.subplots(1, 3, figsize=(PAGE, 1.6))
    bars(axs[0], {"": [accuracy(base, ids[L]) for L in LEVELS]}, [MUTED], width=0.6)
    axs[0].set(ylabel="accuracy (%)", title="(a) Baseline accuracy, test")
    bars(axs[1], {
        "no correct sample (problems)": [100 * np.mean([p["c"] == 0 for p in problems[L]]) for L in LEVELS],
        "hit 1024 tokens (samples)": [100 * sum(p["cap"] for p in problems[L]) / sum(p["n"] for p in problems[L])
                                      for L in LEVELS]}, [BLUE, YELLOW])
    axs[1].set(ylabel="% of training set", title="(b) Training pool")
    axs[1].legend(frameon=False, loc="upper left", fontsize=6)
    axs[1].set_ylim(0, axs[1].get_ylim()[1] * 1.3)
    axs[2].boxplot([[n for p in problems[L] for n in p["lens"]] for L in LEVELS], positions=range(5), widths=0.5,
                   showfliers=False, patch_artist=True, whis=(5, 95), medianprops=dict(color=INK, linewidth=1.0),
                   boxprops=dict(facecolor=BLUE, alpha=0.35, linewidth=0.6),
                   whiskerprops=dict(linewidth=0.6, color=MUTED), capprops=dict(linewidth=0.6, color=MUTED))
    level_axis(axs[2])
    axs[2].set(ylabel="tokens", title="(c) Correct sampled paths")
    fig.subplots_adjust(wspace=0.42)
    save(fig, "fig_pool_qwen")


def tradeoff_figure(budget, name, label_offsets={}):
    fig, ax = plt.subplots(figsize=(COLUMN, 1.9))
    for arm in ("baseline", *SINGLE_PATH):
        run = load_arm(QWEN, arm, budget)
        x, y = mean_tokens(run, run), accuracy(run, run)
        ax.plot(x, y, MARKER[arm], color=COLOR[arm], markersize=5, markeredgecolor="white", markeredgewidth=0.5,
                zorder=3)
        offset = label_offsets.get(arm, (4, 2.5))
        ax.annotate(LABEL[arm], (x, y), textcoords="offset points", xytext=offset, fontsize=6.2,
                    ha="right" if offset[0] < 0 else "left", color=INK)
    ax.set(xlabel="mean output tokens", ylabel="accuracy (%)")
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo - 0.06 * (hi - lo), hi + 0.12 * (hi - lo))
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
    save(fig, name)


def selection_figure(pool):
    problems, _, picks = pool
    rules = SINGLE_PATH[1:]
    length = {rule: np.array([np.mean([paths[0]["token_count"] for i, paths in picks[rule].items()
                                       if problems[i]["level"] == L]) for L in LEVELS]) for rule in SINGLE_PATH}
    fig, ax = plt.subplots(figsize=(COLUMN, 1.75))
    bars(ax, {LABEL[r]: 100 * (length[r] / length["shortest"] - 1) for r in rules}, [COLOR[r] for r in rules])
    ax.set_ylabel("longer than Shortest (%)")
    ax.legend(frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.0), fontsize=5.6, columnspacing=0.6,
              handlelength=1.2)
    save(fig, "fig_selection_qwen")


def budget_figure():
    runs = {budget: load_arm(QWEN, "baseline", budget) for budget in (1024, 2048)}
    ids = by_level(runs[1024])
    fig, axs = plt.subplots(1, 2, figsize=(COLUMN, 1.6))
    colors = ["#b5b5b5", INK]
    bars(axs[0], {f"{b} tokens": [100 * np.mean([truncated(run[i][2], b) for i in ids[L]]) for L in LEVELS]
                  for b, run in runs.items()}, colors)
    bars(axs[1], {f"{b} tokens": [accuracy(run, ids[L]) for L in LEVELS] for b, run in runs.items()}, colors)
    axs[0].set(ylabel="cut off (%)", title="(a) Truncated answers")
    axs[1].set(ylabel="accuracy (%)", title="(b) Accuracy")
    axs[0].legend(frameon=False, loc="upper left", fontsize=6)
    fig.subplots_adjust(wspace=0.5)
    save(fig, "fig_budget_qwen")


if __name__ == "__main__":
    pool = load_pool(QWEN)
    pool_figure(pool)
    tradeoff_figure(1024, "fig_tradeoff_qwen", {"shortest": (4, -9), "longest": (-3, -9)})
    selection_figure(pool)
    budget_figure()
    tradeoff_figure(2048, "fig_tradeoff2048_qwen")
