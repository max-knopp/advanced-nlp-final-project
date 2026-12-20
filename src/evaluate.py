"""Greedy evaluation on MATH-500 or MATH-4.5k."""
import argparse
import json

from transformers import AutoTokenizer

from data import load_math, write_jsonl
from generation import chat_prompt, generate
from math_parser import extract_answers, is_correct

TEST_FILES = {"math500": "data/math/math_test.json", "math4500": "data/math/math4500_test.json"}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--test_set", required=True, choices=TEST_FILES)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--baseline", action="store_true",
                        help="untuned model with chat template; fine-tuned models get the raw question")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    rows = load_math(TEST_FILES[args.test_set], args.model_name)
    for row in rows:
        row["prompt"] = chat_prompt(row["input"], tokenizer) if args.baseline else row["input"]
    outputs = generate(args.model_path, [r["prompt"] for r in rows], args.budget, sample=False)
    for row, (text, token_ids) in zip(rows, outputs):
        row.update(rationale=text, answer=str(extract_answers(row["input"], text, args.model_name)),
                   token_count=len(token_ids) - 1)
    write_jsonl(rows, f"{args.out_dir}/outputs.jsonl")

    summary = {"budget": args.budget, "problems": len(rows),
               "accuracy": 100 * sum(is_correct(r["input"], r["label"], r["answer"]) for r in rows) / len(rows),
               "mean_tokens": sum(r["token_count"] for r in rows) / len(rows)}
    with open(f"{args.out_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(summary)
