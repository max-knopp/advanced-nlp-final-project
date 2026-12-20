"""All result tables of the paper, written to analysis/tables/ as LaTeX."""
import numpy as np

from common import (LABEL, LEVELS, LLAMA, MODEL_LABEL, MULTI_PATH, QWEN, REPO, SINGLE_PATH, accuracy, by_level,
                    compare, difference, hard_k_counts, load_arm, load_pool, mean_tokens, truncated)

OUT = REPO / "analysis" / "tables"
# accuracy and mean tokens of Baseline and Shortest in Munkhbat et al. (2025), Table 14
ORIGINAL = {LLAMA: (44.40, 511.75, 47.20, 433.42), QWEN: (56.80, 605.45, 60.00, 559.09)}


def write(name, columns, header, rows):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.tex").write_text("\n".join(
        [f"\\begin{{tabular}}{{@{{}}{columns}@{{}}}}", "\\toprule", *header, "\\midrule", *rows, "\\bottomrule",
         "\\end{tabular}"]) + "\n")


def row(*cells):
    return " & ".join(cells) + " \\\\"


def span(n, text):
    return f"\\multicolumn{{{n}}}{{@{{}}l}}{{{text}}} \\\\"


def signed(x):
    x = round(x, 1)
    return "0.0" if x == 0 else f"+{x:.1f}" if x > 0 else f"$-${-x:.1f}"


def starred(x, significant):
    return signed(x) + ("$^{*}$" if significant else "")


def versus(run, base, ids):
    d, p = compare(run, base, ids)
    return starred(d, p < 0.05)


def replication_table():
    rows = []
    for model in (LLAMA, QWEN):
        base, shortest = (load_arm(model, arm, test_set="math500") for arm in ("baseline", "shortest"))
        ours = (accuracy(base, base), mean_tokens(base, base), accuracy(shortest, base), mean_tokens(shortest, base))
        for name, source, (a0, t0, a1, t1) in ((MODEL_LABEL[model], "Paper", ORIGINAL[model]), ("", "Ours", ours)):
            rows.append(row(name, source, f"{a0:.1f}", f"{t0:.0f}", f"{a1:.1f}", f"{t1:.0f}", signed(a1 - a0),
                            signed(100 * (t1 / t0 - 1))))
        rows.append("\\midrule")
    write("tab_replication", "llrrrrrr",
          [" & & \\multicolumn{2}{c}{Baseline} & \\multicolumn{2}{c}{Shortest} & & \\\\",
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
           "Model & & Acc & Tok & Acc & Tok & $\\Delta$Acc & $\\Delta$Len\\,\\% \\\\"], rows[:-1])


def main_table(model, budget, name):
    base = load_arm(model, "baseline", budget)
    level5 = by_level(base)["5"]
    rows = []
    for arm in ("baseline", *SINGLE_PATH, *(MULTI_PATH if budget == 1024 else ())):
        run = load_arm(model, arm, budget)
        acc, tokens = accuracy(run, base), mean_tokens(run, base)
        cut = 100 * np.mean([truncated(run[i][2], budget) for i in base])
        deltas = ("--", "--", "--") if arm == "baseline" else (
            versus(run, base, base), versus(run, base, level5), signed(100 * (tokens / mean_tokens(base, base) - 1)))
        if arm == "shortest4":
            rows += ["\\midrule", span(7, "\\textit{More paths per problem}")]
        rows.append(row(LABEL[arm], f"{acc:.1f}", *deltas[:2], f"{tokens:.0f}", deltas[2], f"{cut:.1f}"))
    write(name, "lrrrrrr",
          ["Rule & Acc & $\\Delta$Acc & $\\Delta$L5 & Tok & $\\Delta$Len\\,\\% & Cut\\,\\% \\\\"], rows)


def decompose(run, base, budget):
    """Gain from problems where one of the two answers was cut off, and from problems where neither was."""
    cut = lambda r, i: truncated(r[i][2], budget)
    cut_wins = sum(run[i][1] and not base[i][1] and cut(base, i) for i in base)
    cut_losses = sum(base[i][1] and not run[i][1] and cut(run, i) for i in base)
    fit = [i for i in base if not cut(base, i) and not cut(run, i)]
    fit_wins = sum(run[i][1] and not base[i][1] for i in fit)
    fit_losses = sum(base[i][1] and not run[i][1] for i in fit)
    return difference(cut_wins, cut_losses, len(base)), difference(fit_wins, fit_losses, len(base))


def decomposition_table(model, name):
    cells = {rule: [] for rule in SINGLE_PATH}
    for budget in (1024, 2048):
        base = load_arm(model, "baseline", budget)
        for rule in SINGLE_PATH:
            run = load_arm(model, rule, budget)
            cells[rule] += [versus(run, base, base)]
            cells[rule] += [starred(d, abs(d) > ci) for d, ci in decompose(run, base, budget)]
    write(name, "lrrrrrr",
          [" & \\multicolumn{3}{c}{1024 tokens} & \\multicolumn{3}{c}{2048 tokens} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
           "Rule & $\\Delta$Acc & Cut & Fit & $\\Delta$Acc & Cut & Fit \\\\"],
          [row(LABEL[rule], *c) for rule, c in cells.items()])


def pool_table(pools):
    rows = []
    for model, (problems, usable, _) in pools.items():
        base = load_arm(model, "baseline")
        ids = by_level(base)
        rows.append(span(9, f"\\textit{{{MODEL_LABEL[model]}}}"))
        for L in LEVELS:
            ps = {i: p for i, p in problems.items() if p["level"] == L}
            rows.append(row(
                f"L{L}", str(len(ids[L])), f"{accuracy(base, ids[L]):.1f}", str(len(ps)),
                f"{100 * np.mean([p['c'] == 0 for p in ps.values()]):.1f}",
                f"{np.mean([p['c'] for p in ps.values()]):.1f}",
                f"{np.mean([len(usable[i]) for i in ps if i in usable]):.1f}",
                f"{np.median([n for p in ps.values() for n in p['lens']]):.0f}",
                f"{100 * sum(p['cap'] for p in ps.values()) / sum(p['n'] for p in ps.values()):.1f}"))
        rows.append("\\midrule")
    write("tab_pool", "lrrrrrrrr",
          [" & \\multicolumn{2}{c}{Test (4.5k)} & \\multicolumn{6}{c}{Training pool (16 samples)} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(l){4-9}",
           "Level & $n$ & Acc & $n$ & $c{=}0$\\,\\% & $\\bar c$ & Paths & Len & Cap\\,\\% \\\\"], rows[:-1])


def selection_table(pools):
    rows = []
    for rule in SINGLE_PATH:
        cells = []
        for problems, _, picks in pools.values():
            for levels in ([*LEVELS, "?"], ["5"]):
                ids = [i for i in picks["shortest"] if problems[i]["level"] in levels]
                n, shortest = (np.array([picks[r][i][0]["token_count"] for i in ids]) for r in (rule, "shortest"))
                longer = "" if rule == "shortest" else f" ({100 * np.mean(n > shortest):.0f})"
                cells.append(f"{np.mean(n):.0f}{longer}")
        rows.append(row(LABEL[rule], *cells))
    write("tab_selection", "lrrrr",
          [" & \\multicolumn{2}{c}{Qwen2.5-3B} & \\multicolumn{2}{c}{Llama-3.2-3B} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}", "Rule & all & L5 & all & L5 \\\\"], rows)


def hard_k_table(pools):
    rows = []
    for model, (problems, usable, _) in pools.items():
        sizes = np.array([len(paths) for paths in usable.values()])
        difficulty = np.array([1 - problems[i]["c"] / problems[i]["n"] for i in usable])
        levels = np.array([problems[i]["level"] for i in usable])
        K, used = hard_k_counts(list(usable.values()), difficulty)
        intended = 1 + np.round(difficulty * (K - 1))
        rows.append(span(6, f"\\textit{{{MODEL_LABEL[model]}}} ($K = {K:.1f}$)"))
        for name, values, digits in (
                ("Shortest-4", np.minimum(sizes, 4), 1), ("Hard-k, intended", intended, 1),
                ("Hard-k, used", np.array(used), 1), ("Hard-k, capped (\\%)", 100 * (intended > used), 0)):
            rows.append(row(name, *(f"{values[levels == L].mean():.{digits}f}" for L in LEVELS)))
        rows.append("\\midrule")
    write("tab_hardk", "lrrrrr", [" & L1 & L2 & L3 & L4 & L5 \\\\"], rows[:-1])


def level_table():
    rows = []
    for model in (QWEN, LLAMA):
        base = load_arm(model, "baseline")
        ids = by_level(base)
        accuracies = ", ".join(f"{accuracy(base, ids[L]):.1f}" for L in LEVELS)
        rows.append(span(6, f"\\textit{{{MODEL_LABEL[model]}}} (Baseline: {accuracies})"))
        for arm in (*SINGLE_PATH, *MULTI_PATH):
            run = load_arm(model, arm)
            rows.append(row(LABEL[arm], *(versus(run, base, ids[L]) for L in LEVELS)))
        rows.append("\\midrule")
    write("tab_levels", "lrrrrr", ["Rule & L1 & L2 & L3 & L4 & L5 \\\\"], rows[:-1])


if __name__ == "__main__":
    replication_table()
    for model, tag in ((QWEN, "qwen"), (LLAMA, "llama")):
        main_table(model, 1024, f"tab_main_{tag}")
        main_table(model, 2048, f"tab_budget_{tag}")
        decomposition_table(model, f"tab_decomp_{tag}")
    pools = {model: load_pool(model) for model in (QWEN, LLAMA)}
    pool_table(pools)
    selection_table(pools)
    hard_k_table(pools)
    level_table()
