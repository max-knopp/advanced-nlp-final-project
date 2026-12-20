"""Path selection rules (Sections 3.2 and 3.3 of the paper).

c_i of the n_i samples of problem i are correct, d_i = 1 - c_i / n_i is its difficulty,
and L_i are the lengths of its usable paths.
"""
import random

import numpy as np

SINGLE_PATH = ("shortest", "random", "adaptive", "min_length", "length_matched", "longest")
MULTI_PATH = ("shortest4", "hard_k", "all")


def at_quantile(paths, q):
    target = np.quantile([p["token_count"] for p in paths], q, method="nearest")
    return next(p for p in paths if p["token_count"] == target)


def min_length(paths, d):
    threshold = d * np.median([p["token_count"] for p in paths])
    return next(p for p in paths if p["token_count"] >= threshold)


def match_quantile(pools, ds):
    """q* whose mean selected length is closest to Adaptive's."""
    target = np.mean([at_quantile(p, d)["token_count"] for p, d in zip(pools, ds)])
    grid = np.linspace(0, 1, 201)
    means = [np.mean([at_quantile(p, q)["token_count"] for p in pools]) for q in grid]
    return float(grid[np.argmin(np.abs(np.array(means) - target))])


def hard_k_counts(pools, ds):
    """K and k_i = 1 + round(d_i (K - 1)), capped at |L_i|, with K such that the total matches Shortest-4."""
    sizes, ds = np.array([len(p) for p in pools]), np.array(ds)
    target = np.minimum(sizes, 4).sum()
    counts = lambda K: np.minimum(sizes, 1 + np.round(ds * (K - 1)).astype(int))
    K = min(np.arange(1, 128, 0.01), key=lambda K: abs(counts(K).sum() - target))
    return float(K), counts(K).tolist()


def select(usable, counts, rule, seed=0):
    """usable and counts as returned by data.usable_paths. Returns {id: selected paths}."""
    if rule == "all":
        return usable
    if rule == "shortest":
        return {i: [min(paths, key=lambda p: p["token_count"])] for i, paths in usable.items()}

    ids = sorted(usable, key=int)
    pools = [sorted(usable[i], key=lambda p: (p["token_count"], p["rationale"])) for i in ids]
    ds = [1 - counts[i][0] / counts[i][1] for i in ids]
    if rule == "random":
        rng = random.Random(seed)
        picks = [[rng.choice(p)] for p in pools]
    elif rule == "adaptive":
        picks = [[at_quantile(p, d)] for p, d in zip(pools, ds)]
    elif rule == "min_length":
        picks = [[min_length(p, d)] for p, d in zip(pools, ds)]
    elif rule == "length_matched":
        q = match_quantile(pools, ds)
        print(f"q* = {q:.3f}")
        picks = [[at_quantile(p, q)] for p in pools]
    elif rule == "longest":
        picks = [p[-1:] for p in pools]
    elif rule == "shortest4":
        picks = [p[:4] for p in pools]
    elif rule == "hard_k":
        K, ks = hard_k_counts(pools, ds)
        print(f"K = {K:.1f}")
        picks = [p[:k] for p, k in zip(pools, ks)]
    else:
        raise ValueError(f"unknown rule: {rule}")
    return dict(zip(ids, picks))
