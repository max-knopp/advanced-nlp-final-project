"""Samples 16 reasoning paths per MATH training problem (one of four shards)."""
import argparse

from transformers import AutoTokenizer

from data import load_math, write_jsonl
from generation import chat_prompt, generate
from math_parser import extract_answers

NUM_PATHS, NUM_SHARDS = 16, 4

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--shard", type=int, required=True, choices=range(NUM_SHARDS))
    parser.add_argument("--budget", type=int, default=1024)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    problems = load_math("data/math/math_train.json", args.model_name)
    size = len(problems) // NUM_SHARDS
    rows = [dict(p, prompt=chat_prompt(p["input"], tokenizer))
            for p in problems[args.shard * size : (args.shard + 1) * size] for _ in range(NUM_PATHS)]
    outputs = generate(args.model_path, [r["prompt"] for r in rows], args.budget, sample=True, seed=args.shard)
    for row, (text, token_ids) in zip(rows, outputs):
        row.update(rationale=text, answer=str(extract_answers(row["input"], text, args.model_name)),
                   token_count=len(token_ids) - 1)
    write_jsonl(rows, f"{args.out_dir}/samples_{args.shard}.jsonl")
