import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from data import load_samples, read_jsonl, usable_paths  # noqa: E402
from math_parser import is_correct  # noqa: E402
from selection_rules import MULTI_PATH, SINGLE_PATH, hard_k_counts, select  # noqa: E402

QWEN, LLAMA = "qwen2.5-3b-instruct", "llama-3.2-3b-instruct"
MODEL_LABEL = {QWEN: "Qwen2.5-3B", LLAMA: "Llama-3.2-3B"}
LEVELS = ["1", "2", "3", "4", "5"]
LABEL = {"baseline": "Baseline", "shortest": "Shortest", "random": "Random", "adaptive": "Adaptive",
         "min_length": "Min-length", "length_matched": "Length-matched", "longest": "Longest",
         "shortest4": "Shortest-4", "hard_k": "Hard-k", "all": "All paths"}


def load_run(model, run, test_set="math4500"):
    """{problem id: (level, correct, tokens)}"""
    file = next((REPO / "results" / model / run / test_set).glob("outputs.jsonl*"))
    return {r["_id"]: (str(r["level"]).replace("Level ", ""), is_correct(r["input"], r["label"], r["answer"]), r["token_count"])
            for r in read_jsonl(file)}


def load_arm(model, arm, budget=1024, test_set="math4500"):
    suffix = "" if budget == 1024 else "_e2048" if arm == "baseline" else "_2048"
    return load_run(model, arm + suffix, test_set)


def load_pool(model):
    """Per-problem statistics of the 1,024-token pool, usable paths, and the paths each rule selects."""
    samples = list(load_samples(REPO / "data/generations" / model / "1024"))
    usable, counts = usable_paths(samples, 1024)
    problems = {i: {"c": c, "n": n, "cap": 0, "lens": []} for i, (c, n) in counts.items()}
    for s in samples:
        p = problems[s["_id"]]
        p["level"] = str(s["level"]).replace("Level ", "")
        p["cap"] += truncated(s["token_count"], 1024)
        if is_correct(s["input"], s["label"], s["answer"]):
            p["lens"].append(s["token_count"])
    return problems, usable, {rule: select(usable, counts, rule) for rule in SINGLE_PATH}


def by_level(run):
    return {L: [i for i in run if run[i][0] == L] for L in LEVELS}


def accuracy(run, ids):
    return 100 * sum(run[i][1] for i in ids) / len(ids)


def mean_tokens(run, ids):
    return sum(run[i][2] for i in ids) / len(ids)


def truncated(tokens, budget):
    return tokens >= budget - 1


def difference(wins, losses, n):
    """Paired accuracy difference in points and the half-width of its 95% CI."""
    d = (wins - losses) / n
    return 100 * d, 100 * 1.96 * math.sqrt(max((wins + losses) / n - d * d, 0) / n)


def compare(run, base, ids):
    """Accuracy difference in points and exact McNemar p-value."""
    wins = sum(run[i][1] and not base[i][1] for i in ids)
    losses = sum(base[i][1] and not run[i][1] for i in ids)
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return difference(wins, losses, len(ids))[0], p
