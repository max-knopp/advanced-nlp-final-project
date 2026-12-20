import gzip
import json
from collections import defaultdict
from pathlib import Path

from math_parser import extract_answers, is_correct


def read_jsonl(path):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)


def load_math(path, model_name):
    return [{"_id": str(i), "level": str(row["level"]).replace("Level ", ""), "input": row["problem"],
             "label": str(extract_answers(row["problem"], row["solution"], model_name))}
            for i, row in enumerate(read_jsonl(path))]


def load_samples(pool_dir):
    files = sorted(Path(pool_dir).glob("samples_*.jsonl*"))
    if not files:
        raise FileNotFoundError(f"no samples in {pool_dir}")
    for file in files:
        yield from read_jsonl(file)


def usable_paths(samples, budget):
    """Groups samples by problem. Returns {id: usable paths} and {id: (correct samples, all samples)}.
    Usable paths are correct, not duplicated, and end before the token budget."""
    usable, counts, seen = defaultdict(list), defaultdict(lambda: (0, 0)), set()
    for s in samples:
        correct = is_correct(s["input"], s["label"], s["answer"])
        c, n = counts[s["_id"]]
        counts[s["_id"]] = (c + correct, n + 1)
        if correct and s["rationale"] not in seen:
            seen.add(s["rationale"])
            if s["token_count"] < budget - 1:
                usable[s["_id"]].append({k: s[k] for k in ("input", "rationale", "token_count")})
    return dict(usable), dict(counts)
