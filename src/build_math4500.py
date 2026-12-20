"""Builds MATH-4.5k: the MATH test split without the MATH-500 problems."""
from datasets import load_dataset

from data import read_jsonl, write_jsonl

SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
            "number_theory", "prealgebra", "precalculus"]

if __name__ == "__main__":
    math500 = {row["problem"].strip() for row in read_jsonl("data/math/math_test.json")}
    test = [row for s in SUBJECTS for row in load_dataset("EleutherAI/hendrycks_math", s, split="test")]
    rows = [{k: row[k] for k in ("problem", "solution", "level")} for row in test
            if row["problem"].strip() not in math500]
    assert (len(test), len(rows)) == (5000, 4500)
    write_jsonl(rows, "data/math/math4500_test.json")
